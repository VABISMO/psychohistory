"""Score the engine against resolved events without letting it see the answer.

Why this exists
---------------
The engine can only be trusted at what it claims to do: turn what was knowable
on a date into a probability. This harness takes resolved questions from
``evaluation.dataset`` (each has an ``as_of``, a ``deadline`` and a known
``outcome``), asks the engine for P(question) *as of that date*, and scores the
answers with the existing proper scoring rules in ``evaluation.metrics``.

Contamination
-------------
Retrieval is run through ``retrieve_context(..., as_of=...)``, which drops
evidence published after the cutoff and drops anything undated, so the model is
handed only what a forecaster standing on that date could have read. The prompt
also states the forecast date and forbids using later outcomes.

What this does NOT remove: the model's own parametric knowledge. No amount of
filtering can un-teach a language model that the 2019 election happened, so
these numbers are an **upper bound** on forecasting skill, not an unbiased
measurement. Treat a good score here as "the plumbing works and the model is
coherent", and a bad score as a real finding.

Usage
-----
    # from backend/, with the virtualenv active
    python -m backtest.retrospect --limit 5
    python -m backtest.retrospect --only spain_2019 uk_2019
    python -m backtest.retrospect --dataset historical --limit 10
    python -m backtest.retrospect --dataset all --json results.json

Datasets
--------
``modern``      recent socio-political questions (``evaluation.dataset``) —
                50 records, the "contemporary past" set
``historical``  five eras from Salamis to the fall of the USSR
                (``evaluation.historical``)
``ancient``     3000-500 BC, deep antiquity (``evaluation.historical.ANCIENT``)
``all``         every set, concatenated
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import calibration, metrics
from evaluation.dataset import DATASET
from evaluation.historical import ANCIENT, HISTORICAL
from psychohistory.services import llm
from psychohistory.services.search import retrieve_context

# The whole answer must be the number. Requiring the reply to *start* with it
# (rather than hunting for any number) stops "in 2019 turnout was..." from
# being misread as a probability.
_NUMBER_PREFIX = re.compile(r"\s*(\d+(?:[.,]\d+)?)")

SETS = {
    "modern": DATASET,
    "contemporary": DATASET,
    "historical": HISTORICAL,
    "ancient": ANCIENT,
    "all": DATASET + HISTORICAL + ANCIENT,
}


def parse_probability(text: str) -> Optional[float]:
    """First token of the reply as a probability in ``[0, 1]``.

    Models answer ``0.7``, ``0,70``, ``70`` or ``70%`` — all the same thing.
    Returns ``None`` when the reply does not open with a number, so the run
    reports a failure instead of quietly scoring a rambling answer as 0.5.
    """
    if not text:
        return None
    match = _NUMBER_PREFIX.match(text.strip())
    if not match:
        return None
    try:
        value = float(match.group(1).replace(",", "."))
    except ValueError:
        return None
    if value > 1.0:
        value /= 100.0          # the model answered as a percentage
    return min(1.0, max(0.0, value))


def forecast_prompt(record: dict) -> str:
    """Outcome-blind question: proposition, window and forecast date only.

    Two instructions do the calibration work. The first forbids using later
    knowledge, which the model follows (it scores ~0.02 on events it plainly
    knows happened). The second attacks the failure mode the runs actually
    showed: a systematic -0.25 bias, with events that happened averaging p=0.47
    against a base rate of 0.64. Left alone the model retreats to a cautious
    middle value, so it is told to start from the base rate for this *kind* of
    event and move only as far as the specifics justify.
    """
    return (
        f"Forecast date: {record['as_of']}. Treat this as the present.\n"
        f"Question: {record['question']}\n"
        f"It counts as true only if it happens on or before "
        f"{record['deadline']}.\n"
        "Use only what was knowable by the forecast date, and do not use any "
        "later result or outcome even if you are aware of it.\n"
        "Before choosing a number, weigh the base rate: how often does this "
        "kind of event actually happen? Start there and move only as far as "
        "the specifics justify — do not retreat to a cautious middle value.\n"
        "Answer with ONE number between 0 and 1, written as the first and "
        "only thing in your reply. No units, no explanation, no other text."
    )


async def forecast_one(record: dict) -> Dict[str, object]:
    """Run one retrospective forecast and return its raw ingredients."""
    as_of = record["as_of"]
    started = time.time()
    result: Dict[str, object] = {
        "id": record["id"],
        "question": record["question"],
        "category": record["category"],
        "as_of": as_of,
        "deadline": record["deadline"],
        "resolved_on": record["resolved_on"],
        "outcome": record["outcome"],
    }
    try:
        context = await retrieve_context(record["question"], as_of=as_of)
        raw, model_used = await llm.generate(
            forecast_prompt(record),
            system=(
                "You are a calibration-tested forecaster. You never use "
                "information from after the stated forecast date."
            ),
            timeout=180.0,
        )
        probability = parse_probability(raw)
        result.update(
            model=model_used,
            probability=probability,
            raw_answer=(raw or "")[:200],
            elapsed=round(time.time() - started, 1),
            context_lines=len(context),
            error=None if probability is not None else "unparseable answer",
        )
    except Exception as exc:  # noqa: BLE001 - one bad event must not kill the run
        result.update(
            model=None,
            probability=None,
            raw_answer="",
            elapsed=round(time.time() - started, 1),
            context_lines=0,
            error=f"{type(exc).__name__}: {exc}"[:200],
        )
    print(
        f"  {result['id']:22} as_of={as_of}  "
        f"p={_fmt(result['probability'])}  outcome={record['outcome']}  "
        f"({result['elapsed']}s){'' if result['error'] is None else '  ERROR: ' + str(result['error'])}"
    )
    return result


def _fmt(value: Optional[float]) -> str:
    return "  --  " if value is None else f"{value:5.3f}"


def score(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Proper scoring rules over the events that produced a number."""
    scored = [r for r in results if r.get("probability") is not None]
    if not scored:
        return {"scored": 0}
    ps = [float(r["probability"]) for r in scored]
    ys = [int(r["outcome"]) for r in scored]
    summary = metrics.summarize(ps, ys)
    summary["scored"] = len(scored)
    summary["failed"] = len(results) - len(scored)
    # How much of the error is a fixable calibration shift rather than bad
    # ranking. Reported, not applied: fitting needs ground truth, and the
    # tree's branch probabilities have none to fit against.
    try:
        summary["calibration"] = calibration.evaluate(ps, ys)
    except ValueError:
        summary["calibration"] = None
    return summary


def render(results: List[Dict[str, object]], summary: Dict[str, object]) -> str:
    """Human-readable report: per-event deviations, then aggregate skill."""
    lines = [
        "",
        "=" * 96,
        "RETROSPECTIVE FORECAST REPORT",
        "=" * 96,
        "",
        "Contamination controls applied: evidence published after the cutoff "
        "dropped,",
        "undated sources dropped, macro figures dropped, prompt states the "
        "forecast date.",
        "NOT controlled: the model's parametric knowledge of what happened — "
        "these",
        "scores are an upper bound on skill, not an unbiased measurement.",
        "",
        f"{'id':22} {'as_of':10} {'p':>6} {'y':>2}  {'|p-y|':>6}  resolved",
        "-" * 96,
    ]
    for r in results:
        p = r.get("probability")
        y = int(r["outcome"])
        deviation = "  --  " if p is None else f"{abs(float(p) - y):6.3f}"
        lines.append(
            f"{r['id']:22} {r['as_of']:10} {_fmt(p):>6} {y:>2}  {deviation:>6}  "
            f"{r.get('resolved_on') or 'never'}"
        )

    lines += ["", "-" * 96]
    if summary.get("scored", 0) == 0:
        lines.append("No event produced a parseable probability.")
        return "\n".join(lines)

    lines += [
        f"scored            : {summary['scored']} of {len(results)}"
        + (f"  ({summary['failed']} failed)" if summary.get("failed") else ""),
        f"base rate         : {summary.get('base_rate', 0):.3f}",
        f"brier score       : {summary.get('brier', 0):.4f}   (lower is better)",
        f"log loss          : {summary.get('log_loss', 0):.4f}   (lower is better)",
        f"brier skill       : {summary.get('brier_skill', 0):.4f}   "
        "(>0 beats always predicting the base rate)",
        f"roc auc           : {summary.get('auc', float('nan')):.3f}   "
        "(0.5 = no discrimination)",
        f"ece               : {summary.get('ece', 0):.4f}   (0 = perfectly calibrated)",
        "",
    ]

    cal = summary.get("calibration")
    if cal:
        lines += [
            "If the bias were corrected (Platt scaling, fitted on these very events):",
            f"  mean p           : {cal['mean_p_raw']:.3f} -> {cal['mean_p_calibrated']:.3f}"
            f"  (base rate {cal['base_rate']:.3f})",
            f"  brier            : {cal['brier_raw']:.4f} -> {cal['brier_calibrated']:.4f}"
            f"  ({cal['improvement']:+.4f})",
            f"  ece              : {cal['ece_raw']:.4f} -> {cal['ece_calibrated']:.4f}",
            "  Reported, not applied: this fits on the test events themselves, so it",
            "  shows how much of the error is a fixable shift rather than a ranking",
            "  failure. Production probabilities are untouched — the tree's branches",
            "  have no ground truth to fit against.",
            "",
        ]

    lines += [
        "Reading it:",
        "  brier_skill > 0 and auc > 0.5  -> adds signal beyond the base rate",
        "  brier_skill <= 0               -> no better than guessing the base rate",
        "  ece near 0 with poor auc       -> well-calibrated but uninformative",
        "=" * 96,
    ]
    return "\n".join(lines)


async def run(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    print(f"Backend: {llm.mode()} | default model: {llm.pick_model()}")
    print(f"Running {len(records)} retrospective forecast(s)...\n")
    results = []
    for record in records:
        results.append(await forecast_one(record))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backtest the engine against resolved events."
    )
    parser.add_argument("--dataset", choices=sorted(SETS), default="modern",
                        help="Which record set to run (default: modern).")
    parser.add_argument("--limit", type=int, default=5,
                        help="How many records to run (default 5).")
    parser.add_argument("--only", nargs="+", metavar="ID",
                        help="Run these record ids instead of the first N.")
    parser.add_argument("--json", metavar="PATH",
                        help="Also write the raw results to this JSON file.")
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip the first N records before --limit applies.")
    args = parser.parse_args(argv)

    pool = SETS[args.dataset]
    if args.only:
        wanted = set(args.only)
        records = [r for r in pool if r["id"] in wanted]
        missing = wanted - {r["id"] for r in records}
        if missing:
            print(f"Unknown record ids: {', '.join(sorted(missing))}", file=sys.stderr)
            return 2
    else:
        records = pool[args.offset: args.offset + args.limit]

    if not records:
        print("No records selected.", file=sys.stderr)
        return 2

    print(f"Dataset: {args.dataset} ({len(pool)} records available)")
    results = asyncio.run(run(records))
    summary = score(results)
    print(render(results, summary))

    if args.json:
        Path(args.json).write_text(
            json.dumps({"results": results, "summary": summary}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {args.json}")

    # Exit non-zero when nothing could be scored, so CI can tell "no signal"
    # from "no data".
    return 0 if summary.get("scored") else 1


if __name__ == "__main__":
    raise SystemExit(main())
