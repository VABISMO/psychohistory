import asyncio
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from typing import List, Optional
from urllib.parse import quote, quote_plus

import httpx

from . import datasources
from . import llm
from . import web

# How many of the top-ranked source pages to actually download and read.
READ_PAGES = 5

# Search-query generation goes through the same backend as everything else
# (services/llm.py), so it follows PSYCHO_LLM_PROVIDER. Set PSYCHO_QUERY_MODEL
# to pin one model instead of taking the provider default.
QUERY_MODEL = os.getenv("PSYCHO_QUERY_MODEL") or None

# ---------------------------------------------------------------------------
# URL extraction from the user's prompt
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")


def _extract_urls(prompt: str) -> List[str]:
    """Return every http(s) URL embedded in the user's prompt, deduped."""
    seen = set()
    out: List[str] = []
    for m in _URL_RE.finditer(prompt or ""):
        url = m.group(0).rstrip(".,;:!?")
        key = url.rstrip("/").lower()
        if key not in seen:
            seen.add(key)
            out.append(url)
    return out


# ---------------------------------------------------------------------------
# LLM-generated search query
# ---------------------------------------------------------------------------

_QUERY_SYSTEM = (
    "You are a web-search query generator. Given a user prompt, output a single "
    "concise search query (max 10 words) that would retrieve the most relevant "
    "results on Bing. Strip URLs, imperative verbs (revisa, analiza, define...), "
    "and filler. Output ONLY the query string, nothing else."
)

# Short cache: query -> (expires_at, result)
_QUERY_CACHE: dict = {}
_QUERY_CACHE_TTL = 300.0


async def _llm_generate(prompt: str, system: str = "", num_predict: int = 40,
                        temperature: float = 0.1) -> Optional[str]:
    """One short completion for query rewriting, or None on any failure.

    Routed through :func:`llm.generate` so it honours ``PSYCHO_LLM_PROVIDER``.
    It used to post to Ollama directly and ignore that setting entirely, which
    meant query generation silently degraded to the naive fallback below
    whenever Ollama was down — even with OpenCode perfectly healthy.

    Failure is deliberately swallowed: a worse search query is an acceptable
    outcome, a failed prediction is not, and the caller always has a fallback.
    """
    try:
        text, _ = await llm.generate(
            prompt,
            QUERY_MODEL,
            system=system or None,
            options={
                "num_predict": num_predict,
                "temperature": temperature,
                "num_ctx": 1024,
                "num_thread": 6,
            },
            timeout=30.0,
        )
        return text.strip()
    except Exception as e:
        print(f"[SEARCH] query-gen failed: {type(e).__name__}")
        return None


def _fallback_query(prompt: str) -> str:
    """Naive fallback: strip URLs, collapse whitespace.

    Used when no inference backend answers, so query generation never blocks a
    prediction.
    """
    text = _URL_RE.sub(" ", prompt or "")
    return re.sub(r"\s+", " ", text).strip() or (prompt or "").strip()


async def generate_search_query(prompt: str) -> str:
    """Ask the LLM to produce a clean web-search query from the user's prompt.

    This is fully dynamic: no hardcoded verbs, no domain assumptions. The LLM
    sees the prompt and outputs only what Bing should search for. Falls back to
    a naive URL-strip when no backend answers.
    """
    cache_key = (prompt or "").strip().lower()
    now = time.time()
    cached = _QUERY_CACHE.get(cache_key)
    if cached and cached[0] > now:
        return cached[1]

    raw = await _llm_generate(
        f"User prompt:\n{prompt}\n\nSearch query:",
        system=_QUERY_SYSTEM,
        num_predict=40,
        temperature=0.1,
    )
    # Sanitize: take first line, strip quotes, cap length.
    query = ""
    if raw:
        query = raw.strip().splitlines()[0].strip().strip('"').strip("'")
        query = re.sub(r"^(search query|query|consulta)\s*[:\-]\s*", "", query, flags=re.IGNORECASE)
        query = query[:120].strip()
    if not query or len(query) < 3:
        query = _fallback_query(prompt)
    print(f"[SEARCH] LLM query: '{query}' (raw={raw!r})")
    _QUERY_CACHE[cache_key] = (now + _QUERY_CACHE_TTL, query)
    return query


# Keep a sync alias so existing call-sites that are already async can await it.
_search_query = generate_search_query


CURATED_SOURCES = [
    "World Bank - World Development Indicators (Gini, GDP, governance)",
    "Freedom House - Freedom in the World Report (freedom indices)",
    "Pew Research Center - Social Trust & Polarization surveys",
    "Our World in Data - long-run social and economic indicators",
    "Transparency International - Corruption Perceptions Index",
    "V-Dem Institute - Democracy indices",
    "arXiv / JSTOR - social complexity, networks and resilience",
    "Historical archives - regime transitions, collapses, revolutions",
]

_HEADERS = {
    "User-Agent": (
        "PsychohistoryResearch/1.0 (https://github.com/psychohistory; "
        "psychohistory@users.noreply.github.com) python-httpx"
    )
}


async def _google_news_items(query: str, limit: int = 8) -> List[dict]:
    url = (
        "https://news.google.com/rss/search?"
        f"q={quote_plus(query)}&hl=es&gl=ES&ceid=ES:es"
    )
    try:
        async with httpx.AsyncClient(timeout=12.0, headers=_HEADERS) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
        out = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source = (source_el.text if source_el is not None and source_el.text else "").strip()
            if not title:
                continue
            out.append({
                "title": title,
                "url": link,
                "snippet": " · ".join(x for x in [source, pub] if x),
                "source": "NEWS" + (f" · {source}" if source else ""),
                "published_at": web.parse_rss_date(pub),
            })
        return out
    except Exception as e:
        print(f"[SEARCH] Google News failed: {type(e).__name__}")
        return []


def _iso_date(value: str) -> Optional[date]:
    """Parse a strict ISO date; ``None`` when it is not one.

    Deliberately strict: lexicographic comparison is only valid for ISO
    strings, and a cutoff we cannot parse ("150 BC", "June 1815") cannot be
    ordered against publication dates at all — accepting it as text would let
    a 2026 article through a 480 BC cutoff, because "2026-01-01" < "480 BC".
    """
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except (TypeError, ValueError):
        return None


def filter_as_of(items: List[dict], as_of: Optional[str]) -> List[dict]:
    """Keep only evidence that was publishable on or before ``as_of``.

    This is the contamination guard for point-in-time backtests. Three rules:

    * anything published **after** the cutoff is dropped — a 2026 article about
      a 2019 election states the outcome, so letting it through would turn a
      forecast into a recall exercise;
    * anything **undated** is dropped too, because a source whose publication
      date we cannot establish is exactly as likely to have been written after
      the fact as before (Wikipedia and the curated data feeds are the usual
      offenders);
    * a cutoff that is **not a valid ISO date** drops everything, since no
      source can be proven to predate it. Historical cutoffs ("150 BC") take
      this path, which is correct: none of today's sources existed then.

    ``user`` sources are exempt: a URL the caller supplied explicitly is their
    own evidence and was chosen deliberately, not something we went and found.

    Returns the input unchanged when ``as_of`` is falsy, so ordinary
    predictions keep every source they have today.
    """
    if not as_of:
        return items
    cutoff = _iso_date(as_of)

    kept: List[dict] = []
    for it in items:
        # Exempt first: the user's own evidence is a provenance decision, not a
        # dating one, so it survives even a cutoff we cannot parse.
        if (it.get("source") or "").strip().upper() == "USER":
            kept.append(it)
            continue
        if cutoff is None:
            continue
        published = _iso_date(it.get("published_at") or "")
        if published is not None and published <= cutoff:
            kept.append(it)
    return kept


async def _google_news(query: str, limit: int = 8,
                       as_of: Optional[str] = None) -> List[str]:
    items = filter_as_of(await _google_news_items(query, limit), as_of)
    out = []
    for it in items:
        extra = it["snippet"]
        out.append(f"NEWS: {it['title']}" + (f" ({extra})" if extra else ""))
    return out


async def _wikipedia_items(query: str, limit: int = 3, lang: str = "es") -> List[dict]:
    base = f"https://{lang}.wikipedia.org"
    try:
        async with httpx.AsyncClient(timeout=12.0, headers=_HEADERS) as client:
            s = await client.get(
                f"{base}/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": limit,
                },
            )
            s.raise_for_status()
            titles = [x["title"] for x in s.json().get("query", {}).get("search", [])]

            out = []
            for title in titles:
                summary = await client.get(
                    f"{base}/api/rest_v1/page/summary/{quote(title, safe='')}"
                )
                if summary.status_code == 200:
                    data = summary.json()
                    extract = (data.get("extract") or "").strip()
                    if extract:
                        page_url = (
                            data.get("content_urls", {}).get("desktop", {}).get("page")
                            or f"{base}/wiki/{quote(title, safe='')}"
                        )
                        out.append({
                            "title": f"{title} ({lang.upper()})",
                            "url": page_url,
                            "snippet": extract[:320],
                            "source": f"WIKIPEDIA · {lang.upper()}",
                        })
            return out
    except Exception as e:
        print(f"[SEARCH] Wikipedia failed: {type(e).__name__}")
        return []


async def _wikipedia(query: str, limit: int = 3, lang: str = "es",
                     as_of: Optional[str] = None) -> List[str]:
    # Encyclopedic pages carry no publication date, so under a point-in-time
    # cutoff they are indistinguishable from pages written after the outcome.
    # Dropping them is the conservative choice: less context, no leak.
    if as_of:
        return []
    out = []
    for it in await _wikipedia_items(query, limit, lang):
        title = it["title"].split(" (")[0]
        out.append(f"WIKIPEDIA ({title}): {it['snippet']}")
    return out


async def retrieve_context(prompt: str, max_results: int = 10,
                           as_of: Optional[str] = None) -> List[str]:
    """
    Retrieve real context from the internet: recent news + encyclopedia + curated
    macro sources. Everything is injected into the LLM to ground the predictions.

    ``as_of`` switches on point-in-time mode: only evidence published on or
    before that ISO date survives (see :func:`filter_as_of`). Encyclopedic
    context is dropped entirely in that mode because it is undated.
    """
    q = await generate_search_query(prompt)
    user_urls = _extract_urls(prompt)
    print(f"[SEARCH] Retrieving context for: '{q}' (user_urls={len(user_urls)}"
          + (f", as_of={as_of}" if as_of else "") + ")")

    # Fetch user-provided URLs directly — they are the highest-signal source.
    user_pages_task = web.read_pages(
        [{"url": u} for u in user_urls], limit=len(user_urls) or 1, max_chars=2000
    ) if user_urls else asyncio.sleep(0, result=[])

    news_task = _google_news(q, as_of=as_of)
    wiki_es_task = _wikipedia(q, lang="es", as_of=as_of)
    wiki_en_task = _wikipedia(q, lang="en", as_of=as_of)
    user_pages, news, wiki_es, wiki_en = await asyncio.gather(
        user_pages_task, news_task, wiki_es_task, wiki_en_task
    )
    wiki = wiki_es + wiki_en

    # Rerank + dedup before injecting, and chunk any oversized line.
    news = dedup_and_rerank(news, q, limit=8)
    wiki = dedup_and_rerank(wiki, q, limit=6)

    context: List[str] = []
    context.append(f"USER SCENARIO: {prompt}")
    if user_pages:
        context.append(f"--- USER-PROVIDED PAGES ({len(user_pages)}) ---")
        for p in user_pages:
            title = p.get("title") or p.get("url", "")
            text = p.get("text") or ""
            context.extend(chunk_text(f"PAGE {title}: {text}", max_len=500))
    if news:
        context.append(f"--- RECENT NEWS ({len(news)}) ---")
        for line in news:
            context.extend(chunk_text(line))
    if wiki:
        context.append("--- ENCYCLOPEDIC CONTEXT ---")
        for line in wiki:
            context.extend(chunk_text(line))
    if not news and not wiki and not user_pages:
        context.append("(No live web access; use general knowledge)")

    context.append("--- AVAILABLE DATA SOURCES ---")
    context.append("; ".join(CURATED_SOURCES))

    print(f"[SEARCH] Context: {len(user_pages)} user pages, {len(news)} news, {len(wiki)} wiki entries")
    return context[: max_results + 4]


def _dedupe_sources(items: List[dict]) -> List[dict]:
    """Deduplicate structured sources by URL, then by normalized title."""
    seen = set()
    out = []
    for it in items:
        url = (it.get("url") or "").rstrip("/").lower()
        key = url or re.sub(r"\W+", " ", (it.get("title") or "").lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


async def retrieve_sources(prompt: str, max_results: int = 16,
                           as_of: Optional[str] = None) -> List[dict]:
    """Retrieve structured evidence sources (title, url, snippet, source).

    Same live sources as :func:`retrieve_context` but returned as records so the
    API can surface per-event citations (ROADMAP section E). Deduped by URL.

    ``as_of`` applies the point-in-time filter (:func:`filter_as_of`) so a
    retrospective run cannot see evidence published after the cutoff.
    """
    q = await generate_search_query(prompt)
    user_urls = _extract_urls(prompt)

    # User-provided URLs: open them directly, they are first-class evidence.
    user_page_items: List[dict] = []
    if user_urls:
        pages = await web.read_pages(
            [{"url": u} for u in user_urls], limit=len(user_urls), max_chars=2000
        )
        for p in pages:
            user_page_items.append({
                "title": (p.get("title") or p.get("url", ""))[:200],
                "url": p.get("url", ""),
                "snippet": (p.get("text") or "")[:600],
                "source": "USER",
            })

    news_items, wiki_es_items, wiki_en_items, external_items, bing_news_items, bing_web_items = await asyncio.gather(
        _google_news_items(q),
        _wikipedia_items(q, limit=3, lang="es"),
        _wikipedia_items(q, limit=3, lang="en"),
        datasources.external_sources(q),
        web.bing_news(q, limit=6),
        web.bing_web(q, limit=6),
    )
    # User pages lead, then Bing/web, then news, wiki and external data.
    items = _dedupe_sources(
        user_page_items
        + bing_news_items + bing_web_items + news_items
        + wiki_es_items + wiki_en_items + external_items
    )
    if as_of:
        before = len(items)
        items = filter_as_of(items, as_of)
        print(f"[SEARCH] point-in-time as_of={as_of}: kept {len(items)}/{before} sources")
    # Rank by keyword overlap with the scenario, then actually open the top
    # pages and replace their snippets with the readable article text.
    qwords = set(_keywords(q))
    items.sort(
        key=lambda it: len(qwords & set(_keywords(it.get("title", "") + " " + it.get("snippet", "")))),
        reverse=True,
    )
    # User-provided URLs always stay at the front regardless of keyword score.
    user_urls_norm = {u.rstrip("/").lower() for u in user_urls}
    user_items = [it for it in items if (it.get("url") or "").rstrip("/").lower() in user_urls_norm]
    other_items = [it for it in items if (it.get("url") or "").rstrip("/").lower() not in user_urls_norm]
    items = user_items + other_items

    pages = await web.read_pages(items, limit=READ_PAGES)
    read_by_url = {(p["url"] or "").rstrip("/").lower(): p for p in pages}
    for it in items:
        page = read_by_url.get((it.get("url") or "").rstrip("/").lower())
        if not page:
            continue
        if page.get("title"):
            it["title"] = page["title"][:200]
        if page.get("text"):
            it["snippet"] = page["text"][:600]
    print(f"[SEARCH] Retrieved {len(items)} structured sources ({len(pages)} pages read, {len(user_page_items)} user)")
    return items[:max_results]


# Generic, domain-agnostic "bound-seeking" terms. They are combined with the
# USER'S OWN scenario, so nothing is hardcoded per domain or use-case: the
# queries always adapt to whatever is being predicted.
_BOUND_TERMS = [
    "total seats majority limit",
    "maximum record highest ever",
    "legal cap constitutional limit",
    "capacidad total limite legal",
    "maximo record historico",
]


def _constraint_queries(prompt: str, k: int = 3) -> List[str]:
    """Derive bound-seeking queries from the user's own scenario."""
    return [f"{prompt} {term}" for term in _BOUND_TERMS[:k]]


def _detemporalize(text: str) -> str:
    """Strip temporal qualifiers (years, months, ordinal days) from a scenario.

    Generic and domain-agnostic: it lets a future/hypothetical scenario match the
    institutional Wikipedia article that states the real total or capacity.
    """
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", text)
    text = re.sub(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d{1,2}(?:st|nd|rd|th)\b", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _has_number(line: str) -> bool:
    return bool(re.search(r"\d[\d\.,]*", line))


_CAPACITY_WORDS = (
    "seat", "seats", "escaño", "escaños", "majority", "mayoria", "mayoría",
    "total", "member", "members", "miembros", "capacity", "capacidad",
    "limit", "límite", "tope", "record", "récord", "maximum", "máximo",
    "percent", "quota", "cuota", "bench", "esquinas",
)


def _score_fact(fact: str, scenario: str) -> float:
    """Rank a retrieved line by on-topic overlap + presence of capacity/limit words."""
    f = fact.lower()
    words = [w for w in re.findall(r"\w+", scenario.lower()) if len(w) > 3]
    score = float(sum(1 for w in words if w in f))
    score += 2.0 * sum(1 for w in _CAPACITY_WORDS if w in f)
    return score


# ---------------------------------------------------------------------------
# Retrieval hygiene (ROADMAP section F): dedup, rerank and chunk evidence.
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "will", "are", "was",
    "what", "when", "who", "has", "have", "into", "about", "over", "than",
    "then", "they", "their", "there", "these", "those", "would", "could",
    "should", "there", "which", "while", "your", "para", "como", "sobre",
    "entre", "donde", "cuando", "porque", "este", "esta", "esos", "esas",
}


def _keywords(text: str) -> List[str]:
    return [
        w for w in re.findall(r"\w+", text.lower())
        if len(w) > 3 and w not in _STOPWORDS
    ]


def _normalize_key(text: str) -> str:
    """A coarse key for near-duplicate detection (prefix + first words)."""
    words = re.findall(r"\w+", text.lower().replace("'", "").replace("’", ""))
    return " ".join(words[:12])


def chunk_text(text: str, max_len: int = 320) -> List[str]:
    """Split a long source line into sentence-aware chunks of ~max_len chars."""
    text = text.strip()
    if len(text) <= max_len:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    buf = ""
    for s in sentences:
        if buf and len(buf) + 1 + len(s) > max_len:
            chunks.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        chunks.append(buf)
    return chunks


def dedup_and_rerank(items: List[str], query: str, limit: int | None = None) -> List[str]:
    """Drop near-duplicates and order remaining lines by keyword overlap & length.

    Rank = on-topic keyword overlap with the query, small bonus for carrying a
    number, minus a small penalty for overly long lines. Stable and dependency-free.
    """
    if not items:
        return []
    qwords = set(_keywords(query))
    seen = set()
    scored = []
    for idx, raw in enumerate(items):
        line = raw.strip()
        if not line:
            continue
        key = _normalize_key(line)
        if key in seen:
            continue
        seen.add(key)
        words = set(_keywords(line))
        overlap = len(qwords & words)
        has_num = 1.0 if _has_number(line) else 0.0
        length_penalty = 0.001 * max(0, len(line) - 300)
        score = overlap + 0.5 * has_num - length_penalty
        scored.append((score, -idx, line))
    scored.sort(reverse=True)
    ranked = [line for _, _, line in scored]
    return ranked[:limit] if limit is not None else ranked


async def retrieve_constraints(prompt: str) -> List[str]:
    """Fetch real-world maximums / limits / records for whatever the scenario predicts.

    Runs live web queries built from the scenario plus generic bound-seeking
    terms (Spanish and English Wikipedia + news), then keeps only the retrieved
    lines that carry a concrete number (totals, seat counts, caps, historical
    records, percentages). Every numeric bound comes from the web — none is
    hardcoded.
    """
    q = await generate_search_query(prompt)
    print(f"[SEARCH] Looking up real maximums/limits for: '{q}'")

    tasks = []
    # Direct lookups of the scenario itself (best chance of hitting the
    # institutional article that states the total/capacity).
    tasks.append(_wikipedia(q, limit=2, lang="es"))
    tasks.append(_wikipedia(q, limit=2, lang="en"))
    # De-temporalized lookups: a future scenario matches the standing article
    # that states the real total/capacity (e.g. the chamber's seat count).
    bare = _detemporalize(q)
    if bare:
        tasks.append(_wikipedia(bare, limit=2, lang="es"))
        tasks.append(_wikipedia(bare, limit=2, lang="en"))
    # Bound-seeking queries derived from the user's own scenario.
    for cq in _constraint_queries(q, k=2):
        tasks.append(_wikipedia(cq, limit=1, lang="es"))
        tasks.append(_wikipedia(cq, limit=1, lang="en"))
        tasks.append(_google_news(cq, limit=3))

    results = await asyncio.gather(*tasks)

    facts: List[str] = []
    seen = set()
    for group in results:
        for line in group:
            if not line or not _has_number(line):
                continue
            key = line[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            facts.append(line[:300])

    # Prioritize the on-topic institutional fact that states the real total/cap.
    facts.sort(key=lambda x: _score_fact(x, prompt), reverse=True)
    facts = [f for f in facts if _score_fact(f, prompt) > 0]

    print(f"[SEARCH] Found {len(facts)} real numeric limit/record facts")
    return facts[:6]
