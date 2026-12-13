"""Backfill p_max / p_min on predictions saved before they were stored.

Why this is needed
------------------
``_compute_probability`` always returned three branch probabilities, but only
the first was written to the node. The frontend filled the gap with its own
constants — ``si * (1.1 + 0.1 * magnitude)`` and ``si * 0.4`` — which disagreed
with the model: it displayed 76% / 26% where the model had computed 57% / 10%.

Nodes saved before the fix carry no ``p_max`` / ``p_min``, so the UI would keep
using the invented values for them. This script recomputes the triple from the
data already on each node (magnitude, trend, radiant and depth are all stored)
and then re-runs coupling and actor influence in the same order
``generate_prediction`` does, which reproduces the final state deterministically.

Usage
-----
    # from backend/, with the virtualenv active
    python scripts/backfill_probabilities.py           # dry run, shows a diff
    python scripts/backfill_probabilities.py --write   # applies it

The file is copied to ``predictions.json.bak`` before any write.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psychohistory.config_db import DATA_FILE
from psychohistory.models import PredictionNode
from psychohistory.services.predictor import (
    _apply_actor_influence,
    _apply_coupling,
    _compute_probability,
)


def _flatten(nodes, out=None):
    out = [] if out is None else out
    for node in nodes:
        out.append(node)
        _flatten(node.children, out)
    return out


def backfill_document(doc: dict) -> int:
    """Recompute every node's branch probabilities in place. Returns the count."""
    roots = [PredictionNode.model_validate(n) for n in doc.get("graph_nodes") or []]
    nodes = _flatten(roots)
    if not nodes:
        return 0

    # 1. Reset from the stored event data — magnitude, trend, radiant and depth
    #    are all on the node, so the triple is exactly reproducible.
    for node in nodes:
        triple = _compute_probability(
            node.event.magnitude, node.event.trend, node.event.radiant, node.depth - 1
        )
        node.stability_index = triple[0]
        node.p_max = triple[1]
        node.p_min = triple[2]

    # 2. Re-run the adjustments in generate_prediction's order. Both are
    #    deterministic functions of the tree and the stored actors, so this
    #    reproduces what a fresh run would have produced.
    _apply_coupling(roots)
    _apply_actor_influence(roots)

    # 3. Write back as plain dicts, preserving the document shape.
    doc["graph_nodes"] = [n.model_dump() for n in roots]
    return len(nodes)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true",
                        help="Apply the backfill (default is a dry run).")
    args = parser.parse_args(argv)

    if not DATA_FILE.exists():
        print(f"no predictions file at {DATA_FILE}")
        return 1

    docs = json.loads(DATA_FILE.read_text())
    if isinstance(docs, dict):
        docs = list(docs.values())
    print(f"{len(docs)} predictions at {DATA_FILE}")

    already = missing = 0
    for doc in docs:
        nodes = _flatten(
            [PredictionNode.model_validate(n) for n in doc.get("graph_nodes") or []]
        )
        if nodes and all(n.p_max is not None for n in nodes):
            already += 1
        else:
            missing += 1
    print(f"  already complete: {already}")
    print(f"  needing backfill: {missing}")

    if not missing:
        print("nothing to do")
        return 0
    if not args.write:
        print("dry run — re-run with --write to apply")
        return 0

    for doc in docs:
        backfill_document(doc)

    backup = DATA_FILE.with_suffix(".json.bak")
    shutil.copy2(DATA_FILE, backup)
    DATA_FILE.write_text(json.dumps(docs))
    print(f"wrote {DATA_FILE} (backup at {backup.name})")

    # Verify by re-reading: every node must now carry a coherent triple.
    reloaded = json.loads(DATA_FILE.read_text())
    bad = 0
    for doc in reloaded:
        for node in _flatten(
            [PredictionNode.model_validate(n) for n in doc.get("graph_nodes") or []]
        ):
            if node.p_max is None or node.p_min is None:
                bad += 1
            elif node.p_min > node.p_max:
                bad += 1
    print(f"verification: {'OK' if bad == 0 else f'{bad} incoherent nodes'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
