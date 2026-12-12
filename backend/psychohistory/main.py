from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from .config_db import coll
from .services.search import retrieve_context, retrieve_constraints, retrieve_sources
from .services.datasources import macro_sources, render_facts
from .services.predictor import generate_prediction, save_prediction
from .services.limiter import general_limiter, predict_limiter
from .services.schema import SNIPPET_MAX, TITLE_MAX

app = FastAPI(title="Psychohistory · Future Graph Dynamics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Throttles requests per client (IP) to protect the CPU-bound LLM."""
    client = request.client.host if request.client else "unknown"
    is_predict = request.method == "POST" and request.url.path.startswith("/predict")
    limiter = predict_limiter if is_predict else general_limiter

    if not limiter.check(client):
        retry_after = limiter.retry_after(client)
        return JSONResponse(
            status_code=429,
            content={
                "detail": "Too many requests. Please wait a few seconds before retrying.",
                "retry_after": round(retry_after, 1),
            },
            headers={
                "Retry-After": str(int(retry_after) + 1),
                "Access-Control-Allow-Origin": "*",
            },
        )
    return await call_next(request)


class UserSourceInput(BaseModel):
    """A source supplied by the user for a single prediction (ROADMAP section E)."""
    title: str = ""
    url: str = ""
    text: str = ""


class PredictionRequest(BaseModel):
    prompt: str
    # No default model: leaving it unset makes the backend pick one from the
    # live catalogue (llm.pick_model). A hard-coded name here would drift from
    # the UI's dropdown and from whatever the machine actually has installed.
    prediction_depth: int = 2  # matches the frontend slider's initial value
    model: Optional[str] = None
    # Point-in-time cutoff (ISO date). When set, only evidence published on or
    # before it is retrieved, so a retrospective run cannot see the outcome.
    # None (the default) means "as of now" — every source is fair game.
    as_of: Optional[str] = None
    extra_sources: List[UserSourceInput] = Field(default_factory=list)


def _normalize_user_sources(items: List[UserSourceInput]) -> List[dict]:
    """Turn user-supplied sources into the citation records used downstream.

    Each becomes a first-class citation tagged ``source="USER"`` so it flows into
    grounding, per-event attribution and the global sources list exactly like a
    retrieved source.
    """
    out: List[dict] = []
    for s in items:
        title = (s.title or "").strip()
        url = (s.url or "").strip()
        text = (s.text or "").strip()
        if not (title or url or text):
            continue
        if not title:
            title = (url or text)[:80]
        out.append({
            "title": title[:TITLE_MAX],
            "url": url[:500],
            "snippet": text[:SNIPPET_MAX],
            "source": "USER",
        })
    return out[:20]


@app.get("/")
def read_root():
    return {"service": "Psychohistory · Future Graph Dynamics API", "status": "online"}


@app.get("/health")
def health():
    """Liveness probe.

    Kept alongside ``GET /`` because external tooling conventionally checks
    ``/health``; without it every probe logged a 404 even though the service
    was up. Reports which inference backends are reachable so a probe can
    distinguish "up but unable to forecast" from "up and ready".
    """
    from .services import llm

    backends = llm.backend_status()
    return {
        "status": "online",
        "ready": any(backends.values()),
        "backends": backends,
    }


@app.get("/models")
async def list_models():
    """Models from every enabled backend, best candidate first.

    OpenCode contributes namespaced ``"<provider>/<model>"`` identifiers and
    Ollama its bare tags, so the client can hand any entry straight back as
    ``model`` on ``POST /predict``. Credentials never leave the machine: this
    only reports identifiers and availability.
    """
    from .services import opencode_provider
    from .services.predictor import (
        LLM_PROVIDER,
        _get_available_models,
        _is_opencode_model,
        _pick_model,
    )

    models = _get_available_models()
    if models:
        best = _pick_model(models)
        ordered = [best] + [m for m in models if m != best]
    else:
        ordered = []

    # Single partition pass: _is_opencode_model() is cheap after the
    # catalogue refresh above, but calling it once per model keeps the
    # endpoint O(n) and guarantees both flags describe the same list.
    is_opencode = [_is_opencode_model(m) for m in ordered]
    return {
        "models": ordered,
        "default": ordered[0] if ordered else None,
        "ollama_available": any(not flag for flag in is_opencode),
        "opencode_available": any(is_opencode),
        "opencode": opencode_provider.service_summary(),
        "provider": LLM_PROVIDER,
    }


@app.post("/predict")
async def predict(request: PredictionRequest):
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="The prompt cannot be empty")

    depth = max(1, min(request.prediction_depth, 5))

    try:
        import asyncio as _asyncio

        user_sources = _normalize_user_sources(request.extra_sources)
        context, constraints, sources, macro = await _asyncio.gather(
            retrieve_context(request.prompt, as_of=request.as_of),
            # Institutional caps (chamber sizes, legal maxima) are timeless
            # facts rather than outcomes, so they survive a cutoff.
            retrieve_constraints(request.prompt),
            retrieve_sources(request.prompt, as_of=request.as_of),
            # Macro figures are year-stamped statistics published after the
            # fact — "GDP grew 2.4% in 2019" answers the question. Dropped
            # under a cutoff rather than risking the leak.
            macro_sources(request.prompt) if not request.as_of
            else _asyncio.sleep(0, result=[]),
        )
        # User-provided sources lead, then macro (World Bank/IMF) records, then
        # the freshly retrieved ones — all first-class evidence.
        all_sources = user_sources + macro + sources
        # Readable excerpts (real article text) handed to the model so it can
        # name the actors and facts that actually appear in the news.
        documents = [
            f"{s.get('title', '')} [{s.get('source', '')}]: {s.get('snippet', '')}".strip()
            for s in sources
            if (s.get("snippet") or "").strip()
        ][:8]
        result = await generate_prediction(
            prompt=request.prompt,
            depth=depth,
            context=context,
            model=request.model,
            constraints=constraints,
            sources=all_sources,
            user_sources=user_sources,
            external_facts=render_facts(macro),
            documents=documents,
            as_of=request.as_of,
        )
        await save_prediction(result)
        return {"status": "success", "data": result.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating prediction: {str(e)}")


@app.get("/v1/models")
def openai_models():
    """OpenAI-shaped model listing, for clients that discover by convention.

    Probed by tooling that speaks the OpenAI protocol (110 requests in the log
    before this existed, all 404, all paired with ``/health``). Discovery only:
    ``POST /v1/chat/completions`` is deliberately not implemented, so a client
    that expects a full chat surface gets a clear error here rather than a
    confusing 404 later. Use ``POST /predict`` for generation.
    """
    from .services import llm

    data = [
        {
            "id": ref,
            "object": "model",
            "created": 0,
            "owned_by": ref.split("/", 1)[0] if "/" in ref else "ollama",
        }
        for ref in llm.available_models()
    ]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
def openai_chat_not_supported():
    """Explicit refusal rather than a bare 404.

    A client that discovered this server via ``/v1/models`` would otherwise
    proceed to chat and fail with an unexplained 404. The forecast endpoint has
    a different contract (a whole scenario in, a branching tree out), so it is
    not mapped onto the chat shape.
    """
    return JSONResponse(
        status_code=501,
        content={
            "error": {
                "message": (
                    "This server exposes model discovery only. "
                    "POST /v1/chat/completions is not implemented; "
                    "generate forecasts with POST /predict."
                ),
                "type": "not_implemented",
                "code": "chat_not_supported",
            }
        },
    )


@app.get("/predictions")
async def list_predictions(limit: int = 20):
    """Persisted predictions, newest first.

    Sorted explicitly by ``timestamp`` descending: without a sort the store
    returns insertion order, so the "recent" list quietly stopped being recent
    as soon as ids stopped being monotonic with time.
    """
    docs = list(
        coll.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
    )
    return {"count": len(docs), "predictions": docs}


@app.get("/predictions/{prediction_id}")
async def get_prediction(prediction_id: str):
    doc = coll.find_one({"prediction_id": prediction_id}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return {"status": "success", "data": doc}
