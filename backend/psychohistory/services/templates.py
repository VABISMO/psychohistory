"""Headline and description templates for nodes the LLM does not write.

Every deeper level of a forecast tree is filled from these dictionaries, keyed
by branch (``same`` / ``max`` / ``min``) and selected by rotating through the
actor pool, so sibling boxes differ in subject as well as wording.

Two rules govern the wording, both learned from looking at rendered graphs:

* No template may open with the scenario or prompt — repeating it in every box
  made the whole graph look like the same sentence over and over.
* The shared topic must not lead either: siblings inherit one topic, so a
  topic-first opening gave 93 of 120 nodes an identical 45-character prefix.

Placeholders: ``{actor}`` (a real name from the pool), ``{topic}``/``{Topic}``
(the parent's cleaned headline, lower/upper-cased initial) and ``{date}``.
"""
from __future__ import annotations

NEUTRAL_ACTOR = "the incumbent"

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Headlines used when a node has no inherited topic (roots and repairs).
ROOT_NAMES = {
    "same": [
        "Holding course: {actor}",
        "{actor} keeps the situation stable",
        "{actor} muddles through",
        "No break in the status quo with {actor}",
        "{actor} manages the fallout without changing course",
        "Stalemate around {actor}",
    ],
    "max": [
        "Breakthrough for {actor}",
        "{actor} turns the situation around",
        "{actor} lands the key deal",
        "The odds shift in {actor}'s favour",
        "{actor} emerges strengthened",
        "A clear win for {actor}",
    ],
    "min": [
        "Setback for {actor}",
        "{actor} loses control",
        "{actor} is overwhelmed by the backlash",
        "The situation spirals against {actor}",
        "{actor} is pushed aside",
        "Pressure brings {actor} down",
    ],
}

ROOT_DESCS = {
    "same": [
        "Nothing structural changes before {date}: {actor} holds the line and the "
        "outcome stays unresolved.",
        "{actor} patches the immediate problems without changing course, and the "
        "consequences only surface by {date}.",
        "Pressure on {actor} keeps building, but there is no break before {date}.",
    ],
    "max": [
        "{actor} converts the moment into a durable gain, visible by {date}.",
        "The balance shifts towards {actor}, and the improvement holds into {date}.",
        "{actor} lands the decisive breakthrough that changes the outlook by {date}.",
    ],
    "min": [
        "{actor} faces the sharpest backlash as the situation deteriorates by {date}.",
        "Things break down around {actor}, with the worst of the fallout by {date}.",
        "{actor} is left isolated, and the damage lasts into {date}.",
    ],
}
# Headlines for nodes that inherit a topic from their LLM-written ancestor.
TOPIC_NAMES = {
    "same": [
        "{actor} at the centre of the {topic} deadlock",
        "No breakthrough: {topic} drags on with {actor}",
        "Holding the line: {actor} on the {topic}",
        "{Topic} drifts on as {actor} avoids a break",
        "{actor} absorbs the pressure on the {topic}",
        "Stalemate on the {topic} with {actor} in charge",
    ],
    "max": [
        "Breakthrough: {actor} resolves the {topic}",
        "{actor} turns the {topic} around",
        "{Topic} ends in {actor}'s favour",
        "{actor} lands the deal that settles the {topic}",
        "{Topic} resolved as {actor} delivers",
        "The {topic} breaks in {actor}'s favour",
    ],
    "min": [
        "{actor} loses control of the {topic}",
        "Crisis: the {topic} spirals beyond {actor}",
        "{actor} is overwhelmed by the {topic}",
        "The {topic} collapses while {actor} fails to respond",
        "Backlash against {actor} over the {topic}",
        "{actor} runs out of options on the {topic}",
    ],
}

TOPIC_DESCS = {
    "same": [
        "Nothing structural changes before {date}: pressure on {actor} keeps the "
        "{topic} unresolved.",
        "{actor} patches the immediate problems of the {topic}, but the underlying "
        "position is unchanged by {date}.",
        "The {topic} drifts on without a decisive break, and the real consequences "
        "surface by {date}.",
    ],
    "max": [
        "{actor} breaks the {topic} deadlock and locks in the gain by {date}.",
        "The {topic} resolves in {actor}'s favour, with the benefits clearly "
        "visible by {date}.",
        "A deal from {actor} settles the {topic}, and the improvement holds into "
        "{date}.",
    ],
    "min": [
        "{actor} fails to contain the {topic}, and the worst of the fallout hits "
        "by {date}.",
        "The {topic} deteriorates as pressure on {actor} grows by {date}.",
        "{actor} loses control of the {topic} and the damage lasts into {date}.",
    ],
}
