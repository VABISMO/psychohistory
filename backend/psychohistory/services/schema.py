"""JSON-schema constrained decoding for the prediction tree (ROADMAP section F).

Ollama can be given a JSON *schema* in the ``format`` field (``format`` accepts a
schema object, not just the string ``"json"``). Constraining the grammar means
the model can only emit structurally valid output, so the regex "salvage" parser
becomes a fallback rather than the main line of defence.

This module builds that schema from the requested depth and validates a parsed
response against it, so the caller can log when the constraint was violated.
"""
from typing import Dict, List, Optional, Sequence

TRENDS = ["rising", "stable", "declining", "volatile"]

# Accepted range for an event's year. Shared with predictor, which validates
# what the model actually emitted against the same bounds: two independent
# ranges meant a year the schema allowed could still be rejected downstream.
YEAR_MIN = 2000
YEAR_MAX = 2200

# Field length caps, applied where records are built rather than in the schema
# above. A maxLength constraint would make grammar-constrained decoding *fail*
# on an over-long value instead of truncating it, so the enforcement point is
# the call site — with one named value each instead of a bare slice repeated
# across modules.
TITLE_MAX = 200        # headline / citation title
DESCRIPTION_MAX = 600  # event body, page excerpt handed to the model
SNIPPET_MAX = 300      # citation snippet, one-line fact


def build_tree_schema(semantic_depth: int, include_actors: bool = True) -> Dict:
    """JSON schema for the flat tree: a summary + a list of events.

    ``semantic_depth`` bounds the ``level`` field; the number of events is left
    loose (minItems) because Ollama handles large exact counts poorly and the
    predictor already pads/truncates per level.
    """
    n_min = sum(3 ** lvl for lvl in range(1, max(1, semantic_depth) + 1))

    actor_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {
                "type": "string",
                "enum": [
                    "leader", "head_of_state", "prime_minister", "party",
                    "general", "central_banker", "ceo", "union",
                    "institution", "other",
                ],
            },
            "influence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "age": {"type": "integer", "minimum": 0, "maximum": 120},
            "tenure_years": {"type": "number", "minimum": 0.0},
            "stress": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["name"],
    }

    event_props = {
        "level": {"type": "integer", "minimum": 1, "maximum": max(1, semantic_depth)},
        "name": {"type": "string"},
        "description": {"type": "string"},
        "magnitude": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "trend": {"type": "string", "enum": TRENDS},
        "radiant": {"type": "boolean"},
        "year": {"type": "integer", "minimum": YEAR_MIN, "maximum": YEAR_MAX},
        "date": {"type": "string"},
        "duration": {"type": "string"},
    }
    if include_actors:
        event_props["actors"] = {"type": "array", "items": actor_schema}

    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "events": {
                "type": "array",
                "minItems": n_min,
                "items": {
                    "type": "object",
                    "properties": event_props,
                    "required": ["level", "name", "description"],
                },
            },
        },
        "required": ["summary", "events"],
    }


def validate_flat_tree(parsed: object, semantic_depth: int) -> List[str]:
    """Return a list of human-readable schema violations (empty == valid).

    Deliberately lenient: the goal is to detect structural problems so the caller
    can log/repair, not to reject otherwise-usable output.
    """
    errors: List[str] = []
    if not isinstance(parsed, dict):
        return ["root is not an object"]
    if not isinstance(parsed.get("summary"), str) or not parsed.get("summary", "").strip():
        errors.append("summary missing or empty")
    events = parsed.get("events")
    if not isinstance(events, list):
        return errors + ["events is not a list"]
    if not events:
        errors.append("events list is empty")
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            errors.append(f"event {i} is not an object")
            continue
        lvl = e.get("level")
        if not isinstance(lvl, int) or not (1 <= lvl <= max(1, semantic_depth)):
            errors.append(f"event {i}: bad level {lvl!r}")
        if not str(e.get("name") or "").strip():
            errors.append(f"event {i}: missing name")
        if not str(e.get("description") or "").strip():
            errors.append(f"event {i}: missing description")
        tr = e.get("trend")
        if tr is not None and tr not in TRENDS:
            errors.append(f"event {i}: bad trend {tr!r}")
        actors = e.get("actors")
        if actors is not None and not isinstance(actors, list):
            errors.append(f"event {i}: actors is not a list")
    return errors


# Message fragments that identify a problem kind, longest/most specific first.
# Kept in step with validate_flat_tree() above: a new message needs an entry
# here or it lands in "other".
_PROBLEM_KINDS = (
    "root is not an object",
    "summary missing or empty",
    "events is not a list",
    "events list is empty",
    "actors is not a list",
    "bad level",
    "bad trend",
    "missing name",
    "missing description",
    "is not an object",
)


def summarize_problems(errors: Sequence[str]) -> Dict[str, int]:
    """Group validation messages by kind, e.g. ``{"missing description": 81}``.

    validate_flat_tree() emits one line per offending event, which at depth 4
    is hundreds of near-identical messages — the caller logged the first three
    and the real pattern was invisible. Returning counts lets the log show
    "81 missing description" on one line, so a genuine problem reads as a
    signal instead of noise.
    """
    counts: Dict[str, int] = {}
    for err in errors:
        kind = next((k for k in _PROBLEM_KINDS if k in err), "other")
        counts[kind] = counts.get(kind, 0) + 1
    return counts
