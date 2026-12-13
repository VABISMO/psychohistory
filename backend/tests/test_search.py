"""Tests for retrieval hygiene: dedup, rerank, chunking (ROADMAP section F).

Run:  backend/venv/bin/python backend/tests/test_search.py
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from psychohistory.services.search import (
    chunk_text,
    dedup_and_rerank,
    filter_as_of,
    _keywords,
    _normalize_key,
    _has_number,
)


def test_chunk_text_short_passthrough():
    assert chunk_text("hello world") == ["hello world"]
    assert chunk_text("   ") == []


def test_chunk_text_splits_long():
    text = ". ".join(f"sentence number {i}" for i in range(40)) + "."
    chunks = chunk_text(text, max_len=80)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)  # sentence-aware, near the limit
    assert "sentence" in chunks[0]


def test_keywords_drop_stopwords_and_short():
    kw = _keywords("The economy of Spain will grow because of the recovery")
    assert "the" not in kw and "will" not in kw
    assert "economy" in kw and "spain" in kw and "recovery" in kw


def test_normalize_key_case_and_punct():
    a = _normalize_key("Spain's Economy: Growth!")
    b = _normalize_key("spains economy growth")
    assert a == b


def test_dedup_removes_near_duplicates():
    items = [
        "Spain economy grows strongly this year",
        "Spain economy grows strongly this year",  # exact dup
        "Portugal exports rise sharply",
    ]
    out = dedup_and_rerank(items, "Spain economy")
    assert len(out) == 2


def test_rerank_orders_by_relevance():
    items = [
        "Completely unrelated story about football",
        "Spain economy and elections dominate the news",
        "Weather forecast for the weekend",
    ]
    out = dedup_and_rerank(items, "Spain economy elections")
    assert "Spain economy" in out[0]


def test_rerank_empty():
    assert dedup_and_rerank([], "x") == []
    assert dedup_and_rerank(["  ", ""], "x") == []


def test_rerank_limit():
    items = [f"topic {i} about economy growth" for i in range(10)]
    out = dedup_and_rerank(items, "economy", limit=3)
    assert len(out) == 3


def test_has_number():
    assert _has_number("wins 176 seats") is True
    assert _has_number("no digits here") is False


def _src(published, source="NEWS"):
    return {"title": "t", "url": "https://x.example/a", "published_at": published,
            "source": source}


def test_filter_as_of_keeps_evidence_from_on_or_before_the_cutoff():
    items = [_src("2018-06-01"), _src("2019-01-01"), _src("2019-06-01")]
    kept = filter_as_of(items, "2019-01-01")
    assert [i["published_at"] for i in kept] == ["2018-06-01", "2019-01-01"]


def test_filter_as_of_drops_everything_published_after_the_cutoff():
    # The whole point: a later article states the outcome, so letting it
    # through would turn a forecast into a recall exercise.
    items = [_src("2020-01-01"), _src("2026-05-04")]
    assert filter_as_of(items, "2019-01-01") == []


def test_filter_as_of_drops_undated_sources():
    # An undated page is as likely to have been written after the fact as
    # before, so it cannot be trusted under a cutoff.
    items = [_src(""), _src(None)]
    assert filter_as_of(items, "2019-01-01") == []


def test_filter_as_of_keeps_explicit_user_sources():
    # A URL the caller supplied is their own evidence, chosen deliberately.
    items = [_src("", source="USER"), _src("2026-01-01", source="USER")]
    assert len(filter_as_of(items, "2019-01-01")) == 2


def test_filter_as_of_is_a_noop_without_a_cutoff():
    # Ordinary predictions keep every source they have today.
    items = [_src("2026-05-04"), _src("")]
    assert filter_as_of(items, None) == items
    assert filter_as_of(items, "") == items


def test_filter_as_of_does_not_mutate_the_input():
    items = [_src("2026-01-01"), _src("2018-01-01")]
    filter_as_of(items, "2019-01-01")
    assert len(items) == 2


def test_filter_as_of_compares_dates_not_strings():
    # Lexicographic comparison would pass this: "2026-01-01" < "480 BC",
    # because "2" sorts before "4". A modern article must not survive an
    # ancient cutoff.
    items = [_src("2026-01-01")]
    assert filter_as_of(items, "480 BC") == []


def test_filter_as_of_drops_everything_for_an_unparseable_cutoff():
    # No source can be proven to predate a cutoff we cannot order against,
    # so the conservative answer is none of them.
    items = [_src("2018-06-01"), _src("")]
    assert filter_as_of(items, "June 1815") == []
    assert filter_as_of(items, "150 BC") == []


def test_filter_as_of_accepts_user_sources_even_with_an_unparseable_cutoff():
    # The exemption is about provenance, not about being able to date things.
    items = [_src("", source="USER"), _src("2026-01-01")]
    kept = filter_as_of(items, "150 BC")
    assert [i["source"] for i in kept] == ["USER"]


if __name__ == "__main__":
    tests = [
        (name, fn)
        for name, fn in inspect.getmembers(sys.modules[__name__], inspect.isfunction)
        if name.startswith("test_")
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    sys.exit(1 if failed else 0)
