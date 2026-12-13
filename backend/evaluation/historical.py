"""Resolved historical events spanning five eras, for retrospective scoring.

Companion to :mod:`evaluation.dataset`, which holds recent socio-political
questions. These extend the same record shape backwards so the harness can be
run on periods the model could not have been trained on news for — and, more
usefully, on questions that were genuinely open at the time.

Design rules for a record
-------------------------
* **Open at ``as_of``.** "Will Rome destroy Carthage?" is asked in 150 BC,
  four years before the Third Punic War began. A question whose answer was a
  foregone conclusion measures nothing but recall.
* **Decidable by ``deadline``.** Either it happened inside the window or it
  demonstrably did not; no interpretive judgement calls.
* **Both outcomes represented.** Roughly half are ``outcome=0`` — forecasting
  well is mostly about refusing to over-claim, so a set of only successes
  cannot distinguish skill from optimism.

Date convention
---------------
Modern records use ISO dates so ``as_of <= resolved_on <= deadline`` holds
lexicographically. Ancient records use readable strings (``"150 BC"``), which
do **not** sort correctly as text — ``"45 BC" > "44 BC"`` although 45 BC is
earlier. Validate this list with :func:`chronological`, never with a raw
string comparison.

Contamination
-------------
Nothing here is retrievable: the point-in-time filter drops every modern
source for an ancient cutoff, so these runs answer from the model's own
knowledge under an explicit "you are standing at this date" instruction.
That makes them a test of whether the model can withhold what it knows
happened — a real and hard property, but not an unbiased skill measurement.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

HISTORICAL = [
    # --- ancient ------------------------------------------------------------
    dict(id="salamis_480",
         question="A coalition of Greek city-states defeats Persia in a naval battle by 480 BC",
         category="ancient", as_of="481 BC", deadline="480 BC",
         resolved_on="480 BC", outcome=1),
    dict(id="hannibal_216",
         question="Hannibal leads an army across the Alps into Italy by 216 BC",
         category="ancient", as_of="219 BC", deadline="216 BC",
         resolved_on="218 BC", outcome=1),
    dict(id="alexander_323",
         question="Alexander the Great's empire remains a single state after his death",
         category="ancient", as_of="324 BC", deadline="300 BC",
         resolved_on=None, outcome=0),
    dict(id="caesar_44",
         question="Julius Caesar is still alive at the end of 44 BC",
         category="ancient", as_of="45 BC", deadline="44 BC",
         resolved_on=None, outcome=0),
    dict(id="carthage_146",
         question="Rome destroys the city of Carthage by 146 BC",
         category="ancient", as_of="150 BC", deadline="146 BC",
         resolved_on="146 BC", outcome=1),
    # --- medieval -----------------------------------------------------------
    dict(id="crusade_1204",
         question="The Fourth Crusade captures Constantinople by 1205",
         category="medieval", as_of="1202-01-01", deadline="1205-12-31",
         resolved_on="1204-04-13", outcome=1),
    dict(id="magna_1215",
         question="The English king agrees to a charter limiting his power by 1216",
         category="medieval", as_of="1214-01-01", deadline="1216-12-31",
         resolved_on="1215-06-15", outcome=1),
    dict(id="blackdeath_1350",
         question="The Black Death kills at least a quarter of Europe's population by 1355",
         category="medieval", as_of="1346-01-01", deadline="1355-12-31",
         resolved_on="1353-01-01", outcome=1),
    dict(id="hyw_1453",
         question="England loses all of its territories in France by 1455",
         category="medieval", as_of="1420-01-01", deadline="1455-12-31",
         resolved_on="1453-10-19", outcome=1),
    dict(id="granada_1492",
         question="The Emirate of Granada falls to Castile by 1493",
         category="medieval", as_of="1490-01-01", deadline="1493-12-31",
         resolved_on="1492-01-06", outcome=1),
    # --- early modern -------------------------------------------------------
    dict(id="armada_1588",
         question="Spain's Armada conquers England by 1589",
         category="early_modern", as_of="1587-01-01", deadline="1589-12-31",
         resolved_on=None, outcome=0),
    dict(id="independence_1776",
         question="The American colonies declare independence from Britain by 1777",
         category="early_modern", as_of="1775-04-01", deadline="1777-12-31",
         resolved_on="1776-07-04", outcome=1),
    dict(id="louis_1793",
         question="France executes its king by 1794",
         category="early_modern", as_of="1789-07-14", deadline="1794-12-31",
         resolved_on="1793-01-21", outcome=1),
    dict(id="trafalgar_1805",
         question="France achieves naval superiority over Britain by 1806",
         category="early_modern", as_of="1805-09-01", deadline="1806-12-31",
         resolved_on=None, outcome=0),
    dict(id="waterloo_1815",
         question="Napoleon wins the Battle of Waterloo",
         category="early_modern", as_of="1815-06-15", deadline="1815-06-30",
         resolved_on=None, outcome=0),
    # --- 19th century -------------------------------------------------------
    dict(id="civilwar_1865",
         question="The Confederate States win the American Civil War by 1866",
         category="nineteenth", as_of="1862-07-01", deadline="1866-12-31",
         resolved_on=None, outcome=0),
    dict(id="germany_1871",
         question="Germany unifies under Prussian leadership by 1872",
         category="nineteenth", as_of="1866-08-01", deadline="1872-12-31",
         resolved_on="1871-01-18", outcome=1),
    dict(id="alsace_1871",
         question="France keeps Alsace-Lorraine after its war with Prussia",
         category="nineteenth", as_of="1870-07-01", deadline="1871-12-31",
         resolved_on=None, outcome=0),
    dict(id="tsar_1917",
         question="The Russian tsar abdicates in 1917",
         category="nineteenth", as_of="1917-01-01", deadline="1917-12-31",
         resolved_on="1917-03-02", outcome=1),
    # --- 20th century -------------------------------------------------------
    dict(id="depression_1939",
         question="The US stock market recovers its 1929 peak before 1940",
         category="twentieth", as_of="1930-06-01", deadline="1939-12-31",
         resolved_on=None, outcome=0),
    dict(id="ww2_1946",
         question="The Axis powers win the Second World War by 1946",
         category="twentieth", as_of="1940-06-01", deadline="1946-12-31",
         resolved_on=None, outcome=0),
    dict(id="bretton_1944",
         question="An international conference establishes new monetary rules by 1945",
         category="twentieth", as_of="1943-01-01", deadline="1945-12-31",
         resolved_on="1944-07-22", outcome=1),
    dict(id="heart_1967",
         question="The first successful human-to-human heart transplant happens by 1968",
         category="twentieth", as_of="1960-01-01", deadline="1968-12-31",
         resolved_on="1967-12-03", outcome=1),
    dict(id="sputnik_1957",
         question="The Soviet Union launches an artificial satellite by 1958",
         category="twentieth", as_of="1955-01-01", deadline="1958-12-31",
         resolved_on="1957-10-04", outcome=1),
    dict(id="moon_1970",
         question="The United States lands humans on the Moon by 1970",
         category="twentieth", as_of="1965-01-01", deadline="1970-12-31",
         resolved_on="1969-07-20", outcome=1),
    dict(id="berlin_1990",
         question="The Berlin Wall opens to free passage by 1990",
         category="twentieth", as_of="1987-01-01", deadline="1990-12-31",
         resolved_on="1989-11-09", outcome=1),
    dict(id="sa_1994",
         question="South Africa holds a universal democratic election by 1995",
         category="twentieth", as_of="1990-02-01", deadline="1995-12-31",
         resolved_on="1994-04-27", outcome=1),
    dict(id="ussr_1995",
         question="The Soviet Union still exists as a state in 1995",
         category="twentieth", as_of="1988-01-01", deadline="1995-12-31",
         resolved_on=None, outcome=0),
]

# "481 BC" -> -481, "2019-01-01" -> 2019. Enough resolution for ordering a
# window of years; exact days are irrelevant at this granularity.
_BC_RE = re.compile(r"^(\d+)\s*BC$", re.I)


def year_of(value: Optional[str]) -> Optional[int]:
    """Calendar year of an ISO date or a ``"150 BC"`` string (negative if BC)."""
    if not value:
        return None
    text = value.strip()
    match = _BC_RE.match(text)
    if match:
        return -int(match.group(1))
    try:
        return int(text[:4])
    except (ValueError, TypeError):
        return None


def chronological(record: Dict[str, object]) -> bool:
    """True when ``as_of`` precedes the window and any resolution sits in it.

    Uses :func:`year_of` rather than string ordering, because "45 BC" sorts
    after "44 BC" while happening before it.
    """
    start = year_of(record.get("as_of"))            # type: ignore[arg-type]
    end = year_of(record.get("deadline"))            # type: ignore[arg-type]
    if start is None or end is None or start > end:
        return False
    resolved = year_of(record.get("resolved_on"))    # type: ignore[arg-type]
    if record.get("outcome") == 1:
        return resolved is not None and start <= resolved <= end
    # outcome 0: it must either never have happened, or happened outside the
    # window — otherwise the label is wrong.
    return resolved is None or resolved > end


def by_id(records: Optional[List[Dict[str, object]]] = None) -> Dict[str, Dict[str, object]]:
    records = HISTORICAL if records is None else records
    return {r["id"]: r for r in records}  # type: ignore[index]
