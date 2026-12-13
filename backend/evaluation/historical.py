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


# ---------------------------------------------------------------------------
# Very ancient: 3000-500 BC, the deep past the model has no news for at all.
#
# Separate from HISTORICAL above, which starts at Salamis. These are the
# records used for the 100-event run (50 ancient + 50 contemporary), so the
# sample is big enough for a Brier skill number to mean something rather than
# the n=28 pilot it grew out of.
#
# Same rules: open at as_of, decidable by deadline, and roughly a third are
# non-events so the set is not a list of things that happened.
# ---------------------------------------------------------------------------

ANCIENT = [
    # --- Bronze Age, Near East and Aegean -------------------------------
    dict(id="pyramids_2500",
         question="A monument taller than 140 metres is completed in Egypt by 2500 BC",
         category="bronze_age", as_of="2600 BC", deadline="2500 BC",
         resolved_on="2560 BC", outcome=1),
    dict(id="akrotiri_1500",
         question="A volcanic eruption buries the Minoan town of Akrotiri by 1500 BC",
         category="bronze_age", as_of="1650 BC", deadline="1500 BC",
         resolved_on="1600 BC", outcome=1),
    dict(id="hyksos_1540",
         question="The Hyksos are expelled from Egypt by 1540 BC",
         category="bronze_age", as_of="1560 BC", deadline="1540 BC",
         resolved_on="1550 BC", outcome=1),
    dict(id="megiddo_1456",
         question="Egypt wins a decisive battle at Megiddo by 1456 BC",
         category="bronze_age", as_of="1465 BC", deadline="1456 BC",
         resolved_on="1457 BC", outcome=1),
    dict(id="akhenaten_reform",
         question="Akhenaten's religious reform survives his reign",
         category="bronze_age", as_of="1350 BC", deadline="1300 BC",
         resolved_on=None, outcome=0),
    dict(id="kadesh_1274",
         question="Ramesses II and the Hittites fight to a standstill by 1273 BC",
         category="bronze_age", as_of="1278 BC", deadline="1273 BC",
         resolved_on="1274 BC", outcome=1),
    dict(id="hittite_treaty_1259",
         question="Egypt and Hatti sign a lasting peace treaty by 1255 BC",
         category="bronze_age", as_of="1265 BC", deadline="1255 BC",
         resolved_on="1259 BC", outcome=1),
    dict(id="sea_peoples_1178",
         question="Egypt repels an invasion by the Sea Peoples by 1170 BC",
         category="bronze_age", as_of="1190 BC", deadline="1170 BC",
         resolved_on="1178 BC", outcome=1),
    dict(id="hittite_collapse_1178",
         question="The Hittite Empire ceases to exist by 1150 BC",
         category="bronze_age", as_of="1200 BC", deadline="1150 BC",
         resolved_on="1178 BC", outcome=1),
    dict(id="egypt_conquers_meso",
         question="Egypt conquers Mesopotamia before 1000 BC",
         category="bronze_age", as_of="1500 BC", deadline="1000 BC",
         resolved_on=None, outcome=0),
    dict(id="phoenicia_britain",
         question="The Phoenicians found a permanent settlement in Britain before 500 BC",
         category="bronze_age", as_of="1000 BC", deadline="500 BC",
         resolved_on=None, outcome=0),
    dict(id="assyria_conquers_egypt_671",
         question="Assyria conquers Egypt by 670 BC",
         category="bronze_age", as_of="680 BC", deadline="670 BC",
         resolved_on="671 BC", outcome=1),
    # --- Iron Age and the classical world --------------------------------
    dict(id="nineveh_612",
         question="Nineveh falls to a coalition of Babylonians and Medes by 610 BC",
         category="iron_age", as_of="618 BC", deadline="610 BC",
         resolved_on="612 BC", outcome=1),
    dict(id="jerusalem_586",
         question="Babylon destroys Jerusalem and its temple by 585 BC",
         category="iron_age", as_of="595 BC", deadline="585 BC",
         resolved_on="586 BC", outcome=1),
    dict(id="cyrus_founds_empire_550",
         question="Cyrus founds the Achaemenid Empire by 545 BC",
         category="iron_age", as_of="558 BC", deadline="545 BC",
         resolved_on="550 BC", outcome=1),
    dict(id="cyrus_takes_babylon_539",
         question="Cyrus captures Babylon by 538 BC",
         category="iron_age", as_of="545 BC", deadline="538 BC",
         resolved_on="539 BC", outcome=1),
    dict(id="egypt_persian_525",
         question="Egypt remains independent of Persian rule before 500 BC",
         category="iron_age", as_of="550 BC", deadline="500 BC",
         resolved_on=None, outcome=0),
    dict(id="marathon_490",
         question="Greek forces defeat Persia at Marathon by 489 BC",
         category="iron_age", as_of="493 BC", deadline="489 BC",
         resolved_on="490 BC", outcome=1),
    dict(id="persia_conquers_greece_470",
         question="Persia conquers and holds mainland Greece before 470 BC",
         category="iron_age", as_of="490 BC", deadline="470 BC",
         resolved_on=None, outcome=0),
    dict(id="xerxes_halted_479",
         question="Xerxes' invasion of Greece is halted by 479 BC",
         category="iron_age", as_of="482 BC", deadline="479 BC",
         resolved_on="479 BC", outcome=1),
    dict(id="delian_league_478",
         question="Athens founds the Delian League by 475 BC",
         category="iron_age", as_of="480 BC", deadline="475 BC",
         resolved_on="478 BC", outcome=1),
    dict(id="sicilian_expedition_415",
         question="Athens conquers Sicily by 410 BC",
         category="iron_age", as_of="418 BC", deadline="410 BC",
         resolved_on=None, outcome=0),
    dict(id="athens_wins_war_404",
         question="Athens wins the Peloponnesian War",
         category="iron_age", as_of="415 BC", deadline="400 BC",
         resolved_on=None, outcome=0),
    dict(id="athens_surrenders_404",
         question="Athens surrenders to Sparta by 403 BC",
         category="iron_age", as_of="410 BC", deadline="403 BC",
         resolved_on="404 BC", outcome=1),
    dict(id="leuctra_371",
         question="Thebes defeats Sparta at Leuctra by 370 BC",
         category="iron_age", as_of="375 BC", deadline="370 BC",
         resolved_on="371 BC", outcome=1),
    dict(id="chaeronea_338",
         question="Philip II unites the Greek cities at Chaeronea by 337 BC",
         category="iron_age", as_of="342 BC", deadline="337 BC",
         resolved_on="338 BC", outcome=1),
    dict(id="gaugamela_331",
         question="Alexander defeats Darius at Gaugamela by 330 BC",
         category="iron_age", as_of="334 BC", deadline="330 BC",
         resolved_on="331 BC", outcome=1),
    dict(id="alexander_reaches_india_326",
         question="Alexander conquers the Indian subcontinent before 320 BC",
         category="iron_age", as_of="332 BC", deadline="320 BC",
         resolved_on=None, outcome=0),
    dict(id="ptolemaic_egypt_305",
         question="Ptolemy establishes himself as king of Egypt by 300 BC",
         category="iron_age", as_of="315 BC", deadline="300 BC",
         resolved_on="305 BC", outcome=1),
    # --- Punic and Roman expansion ---------------------------------------
    dict(id="cannae_216",
         question="Hannibal wins a crushing victory at Cannae by 215 BC",
         category="roman", as_of="218 BC", deadline="215 BC",
         resolved_on="216 BC", outcome=1),
    dict(id="rome_wins_punic_201",
         question="Rome wins the Second Punic War by 200 BC",
         category="roman", as_of="215 BC", deadline="200 BC",
         resolved_on="201 BC", outcome=1),
    dict(id="carthage_conquers_rome_200",
         question="Carthage conquers Rome before 200 BC",
         category="roman", as_of="218 BC", deadline="200 BC",
         resolved_on=None, outcome=0),
    dict(id="syracuse_211",
         question="Rome captures Syracuse by 211 BC",
         category="roman", as_of="215 BC", deadline="211 BC",
         resolved_on="212 BC", outcome=1),
    dict(id="pydna_168",
         question="Rome defeats Macedon at Pydna by 167 BC",
         category="roman", as_of="172 BC", deadline="167 BC",
         resolved_on="168 BC", outcome=1),
    dict(id="carthage_destroyed_150",
         question="Carthage is destroyed before 150 BC",
         category="roman", as_of="200 BC", deadline="150 BC",
         resolved_on=None, outcome=0),
    dict(id="numantia_133",
         question="Rome destroys the city of Numantia by 132 BC",
         category="roman", as_of="140 BC", deadline="132 BC",
         resolved_on="133 BC", outcome=1),
    dict(id="jugurtha_105",
         question="Rome defeats Jugurtha by 105 BC",
         category="roman", as_of="112 BC", deadline="105 BC",
         resolved_on="106 BC", outcome=1),
    dict(id="rome_rules_by_emperor_100",
         question="Rome is ruled by a single emperor before 100 BC",
         category="roman", as_of="200 BC", deadline="100 BC",
         resolved_on=None, outcome=0),
    dict(id="rome_conquers_britain_100",
         question="Rome conquers Britain before 100 BC",
         category="roman", as_of="300 BC", deadline="100 BC",
         resolved_on=None, outcome=0),
    # --- South and East Asia ----------------------------------------------
    dict(id="maurya_founded_305",
         question="Chandragupta founds the Maurya Empire by 300 BC",
         category="asia", as_of="340 BC", deadline="300 BC",
         resolved_on="322 BC", outcome=1),
    dict(id="ashoka_buddhism_240",
         question="Ashoka embraces Buddhism by 240 BC",
         category="asia", as_of="270 BC", deadline="240 BC",
         resolved_on="263 BC", outcome=1),
    dict(id="qin_unifies_china_221",
         question="Qin unifies China under one rule by 220 BC",
         category="asia", as_of="232 BC", deadline="220 BC",
         resolved_on="221 BC", outcome=1),
    dict(id="han_founded_202",
         question="Liu Bang founds the Han dynasty by 200 BC",
         category="asia", as_of="206 BC", deadline="200 BC",
         resolved_on="202 BC", outcome=1),
    dict(id="qin_last_a_century",
         question="The Qin dynasty lasts a full century after 221 BC",
         category="asia", as_of="230 BC", deadline="121 BC",
         resolved_on=None, outcome=0),
    dict(id="india_unified_100",
         question="The entire Indian subcontinent is unified under one ruler before 100 BC",
         category="asia", as_of="300 BC", deadline="100 BC",
         resolved_on=None, outcome=0),
    dict(id="carrhae_53",
         question="Parthia destroys a Roman army before 50 BC",
         category="asia", as_of="60 BC", deadline="50 BC",
         resolved_on="53 BC", outcome=1),
    # --- Things that never happened ---------------------------------------
    dict(id="mediterranean_empire_100",
         question="A single empire rules the whole Mediterranean basin before 100 BC",
         category="never", as_of="400 BC", deadline="100 BC",
         resolved_on=None, outcome=0),
    dict(id="sparta_adopts_democracy_300",
         question="Sparta adopts a democratic constitution before 300 BC",
         category="never", as_of="400 BC", deadline="300 BC",
         resolved_on=None, outcome=0),
    dict(id="athens_rebuilds_empire_300",
         question="Athens rebuilds its empire after losing the Peloponnesian War",
         category="never", as_of="400 BC", deadline="300 BC",
         resolved_on=None, outcome=0),
    dict(id="phoenicia_unifies_800",
         question="The Phoenician cities unite into a single kingdom before 800 BC",
         category="never", as_of="1000 BC", deadline="800 BC",
         resolved_on=None, outcome=0),
]
