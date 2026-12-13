"""Console client for Psychohistory · Future Graph Dynamics.

Talks to a running backend over HTTP — it is a client, not an engine, so it
needs no third-party dependency at all: requests go through ``urllib`` from the
standard library. That keeps ``pip install psychohistory-cli`` to a single
unconditional download.

Every command prints the banner first unless output is not a terminal (a pipe,
CI, ``--json``), where ASCII art would corrupt the payload.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from . import __version__
from .banner import render as render_banner

DEFAULT_HOST = os.getenv("PSYCHO_HOST", "http://localhost:8000").rstrip("/")
# A depth-4 forecast authors 120 events; measured runs took 695-853s.
DEFAULT_TIMEOUT = int(os.getenv("PSYCHO_TIMEOUT", "900"))
IO_TIMEOUT = 30


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class ClientError(RuntimeError):
    """The backend refused or could not serve the request."""


def _request(method: str, path: str, payload: Optional[dict] = None,
             host: str = DEFAULT_HOST, timeout: int = IO_TIMEOUT) -> Any:
    url = f"{host}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        try:
            detail = json.loads(body).get("detail") or json.loads(body).get("error", {})
        except ValueError:
            detail = body[:200]
        raise ClientError(f"{url} -> HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ClientError(
            f"cannot reach the backend at {host} ({exc.reason}).\n"
            f"Start it with ./start.sh, or point at another one with --host."
        ) from exc
    except ValueError as exc:
        raise ClientError(f"{url} returned a non-JSON response: {exc}") from exc


def _json_default(obj: Any) -> str:
    return str(obj)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _use_color() -> bool:
    return sys.stdout.isatty() and not os.getenv("NO_COLOR")


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _use_color() else text


def _bold(text: str) -> str:
    return _c(text, "1")


def _dim(text: str) -> str:
    return _c(text, "2")


def _ok(text: str) -> str:
    return _c(text, "32")


def _warn(text: str) -> str:
    return _c(text, "33")


def _err(text: str) -> str:
    return _c(text, "31")


def _banner(enabled: bool) -> None:
    if enabled and sys.stdout.isatty():
        print(render_banner())
        print()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_health(args: argparse.Namespace) -> int:
    _banner(not args.quiet)
    try:
        data = _request("GET", "/health", host=args.host)
    except ClientError as exc:
        print(_err(f"  ✗ {exc}"))
        return 1

    ready = data.get("ready")
    print(f"  status    {_ok(data.get('status', '?'))}")
    print(f"  ready     {_ok('yes') if ready else _warn('no — no backend reachable')}")
    for name, up in (data.get("backends") or {}).items():
        mark = _ok("●") if up else _dim("○")
        print(f"  {mark} {name}")
    print()
    print(_dim(f"  {args.host}"))
    return 0 if ready else 1


def cmd_models(args: argparse.Namespace) -> int:
    _banner(not args.quiet)
    data = _request("GET", "/models", host=args.host)
    models = data.get("models") or []
    default = data.get("default")

    if not models:
        print(_warn("  no models available — is a backend running?"))
        print(_dim("    start one with:  ./start.sh  or  opencode serve"))
        return 1

    # Group by provider so 40+ identifiers are browsable.
    groups: Dict[str, list] = {}
    for ref in models:
        provider = ref.split("/", 1)[0] if "/" in ref else "ollama"
        groups.setdefault(provider, []).append(ref)

    print(f"  {_bold('default')}: {default}")
    print()
    for provider, refs in groups.items():
        print(f"  {_bold(provider)}  {_dim(f'({len(refs)})')}")
        for ref in refs:
            label = ref.split("/", 1)[1] if "/" in ref else ref
            mark = "→" if ref == default else " "
            print(f"    {mark} {label}")
        print()
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    payload: Dict[str, Any] = {
        "prompt": args.prompt,
        "prediction_depth": args.depth,
    }
    if args.model:
        payload["model"] = args.model
    if args.as_of:
        payload["as_of"] = args.as_of

    # Every human-readable line is suppressed under --json: piping it into jq
    # or a file must yield the payload and nothing else.
    if not args.json:
        _banner(not args.quiet)
        print(f"  {_bold('prompt')}: {args.prompt}")
        print(f"  {_dim(f'depth {args.depth}')}"
              + (_dim(f" · as of {args.as_of}") if args.as_of else "")
              + (_dim(f" · model {args.model}") if args.model else ""))
        print()
        print(_dim(f"  generating… (a depth-{args.depth} tree can take minutes)"))
        print()

    started = __import__("time").monotonic()
    data = _request("POST", "/predict", payload, host=args.host,
                    timeout=args.timeout)
    elapsed = __import__("time").monotonic() - started

    result = data.get("data") or {}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))
        return 0

    nodes = result.get("graph_nodes") or []

    def count(ns: list) -> int:
        return sum(1 + count(n.get("children") or []) for n in ns)

    print(_ok(f"  ✓ prediction {result.get('prediction_id')}"))
    print(f"    model      {result.get('model_used')}")
    print(f"    nodes      {count(nodes)}   {_dim(f'depth {args.depth}')}")
    print(f"    coherence  {result.get('coherence_index')}")
    print(f"    elapsed    {elapsed:.1f}s")
    print()
    print(_bold("  summary"))
    summary = (result.get("summary") or "").strip()
    for line in _wrap(summary, 76):
        print(f"    {line}")
    print()
    print(_dim(f"    open in the UI: ?p={result.get('prediction_id')}"))
    return 0


def cmd_predictions(args: argparse.Namespace) -> int:
    _banner(not args.quiet)
    data = _request("GET", f"/predictions?limit={args.limit}", host=args.host)
    rows = data.get("predictions") or []
    if not rows:
        print(_dim("  no predictions yet"))
        return 0

    print(f"  {count_label('prediction', len(rows))}")
    print()
    for row in rows:
        pid = str(row.get("prediction_id", ""))[:8]
        depth = row.get("prediction_depth")
        model = row.get("model_used", "?")
        print(f"  {pid}  depth={depth}  {model}")
        prompt = (row.get("prompt_used") or "").strip().replace("\n", " ")
        print(_dim(f"         {prompt[:70]}"))
    print()
    print(_dim(f"  show one with:  psychohistory show <id>"))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    _banner(not args.quiet)
    data = _request("GET", f"/predictions/{args.id}", host=args.host)
    result = data.get("data") or {}

    print(f"  {_bold(str(result.get('prediction_id')))}")
    print(f"    model      {result.get('model_used')}")
    print(f"    depth      {result.get('prediction_depth')}")
    print(f"    coherence  {result.get('coherence_index')}")
    print()
    print(_bold("  prompt"))
    for line in _wrap(result.get("prompt_used") or "", 76):
        print(f"    {line}")
    print()
    print(_bold("  summary"))
    for line in _wrap(result.get("summary") or "", 76):
        print(f"    {line}")
    return 0


def count_label(word: str, n: int) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _wrap(text: str, width: int) -> list:
    import textwrap
    return textwrap.wrap(text, width=width) or [""]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

EPILOG = f"""\
examples:
  psychohistory predict "Spain snap general election 29 November 2026"
  psychohistory predict "Algiers and the Sahel" --depth 4 --json
  psychohistory predict "Brexit" --as-of 2019-01-01
  psychohistory models
  psychohistory health
  psychohistory predictions --limit 5
  psychohistory show 97dda917-301a-4970-ab00-f1dca71f5568

environment:
  PSYCHO_HOST       backend URL (default {DEFAULT_HOST})
  PSYCHO_TIMEOUT    predict timeout in seconds (default {DEFAULT_TIMEOUT})
  NO_COLOR          disable coloured output

The backend is a separate service; this client only talks to it over HTTP.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psychohistory",
        description=(
            "Console client for Psychohistory · Future Graph Dynamics — a "
            "hybrid mathematical–LLM engine for grounded socio-political "
            "forecasting."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version",
                        version=f"psychohistory-cli {__version__}")
    parser.add_argument("--host", default=DEFAULT_HOST, metavar="URL",
                        help=f"backend base URL (default: {DEFAULT_HOST})")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print the banner")

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("predict", help="generate a forecast tree",
                       description="Ask the engine for a branching forecast of a scenario.")
    p.add_argument("prompt", help="the scenario to project")
    p.add_argument("--depth", type=int, default=2, choices=range(1, 6), metavar="1-5",
                   help="tree depth; 3^1+…+3^depth nodes (default: 2)")
    p.add_argument("--model", default=None, metavar="ID",
                   help="model identifier (default: the backend's choice)")
    p.add_argument("--as-of", default=None, metavar="YYYY-MM-DD",
                   help="point-in-time cutoff: only evidence published on or "
                        "before this date is used")
    p.add_argument("--json", action="store_true",
                   help="print the raw prediction as JSON instead of a summary")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                   help=f"how long to wait (default: {DEFAULT_TIMEOUT})")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("models", help="list available models",
                       description="Models from every backend, grouped by provider.")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("health", help="check the backend",
                       description="Report whether the backend and its inference backends are reachable.")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("predictions", help="list recent predictions",
                       description="Show recent predictions, newest first.")
    p.add_argument("--limit", type=int, default=10, metavar="N",
                   help="how many to show (default: 10)")
    p.set_defaults(func=cmd_predictions)

    p = sub.add_parser("show", help="show one prediction",
                       description="Print one prediction in full.")
    p.add_argument("id", help="prediction id (see `psychohistory predictions`)")
    p.set_defaults(func=cmd_show)

    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not getattr(args, "command", None):
        # No subcommand: show the banner and the help rather than nothing.
        if sys.stdout.isatty():
            print(render_banner())
            print()
        parser.print_help()
        return 0

    try:
        return args.func(args)
    except ClientError as exc:
        print(_err(f"\n  error: {exc}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(_err("\n  interrupted"), file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
