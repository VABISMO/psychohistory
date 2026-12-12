r"""OpenCode backend adapter (ROADMAP section F).

Why this exists
---------------
Ollama is *local* inference only: it runs models that are physically pulled onto
this machine. OpenCode is the complementary integration — it is a local service
that fronts **whatever providers the machine is already configured with**
(cloud models, hosted endpoints, subscriptions). Talking to OpenCode therefore
gives this engine access to online models using the machine's existing
configuration, with **zero credentials of our own**.

Credential policy (important)
----------------------------
This module never stores, prints or transmits a secret of its own. It reads the
OpenCode *service registration* file that OpenCode itself writes:

    $XDG_STATE_HOME/opencode/service.json      (default ~/.local/state/...)

That file holds ``{id, url, pid, version, password}``, is created mode ``0600``
and lives **outside** this repository. The ``password`` is the shared secret of
the local OpenCode service, not a provider API key — OpenCode keeps the real
provider credentials in its own store and never exposes them through this
adapter. We only forward it as an HTTP Basic credential on ``127.0.0.1``.

For a remote or containerised OpenCode the same fields can be supplied by
environment instead (``OPENCODE_SERVICE_URL`` / ``OPENCODE_SERVICE_PASSWORD``),
which keeps secrets in the process environment rather than in source.

HTTP surface used (OpenCode V2 server API)
------------------------------------------
    GET  /api/info                      liveness + version
    GET  /api/model                     catalogue -> Model.Info[]
    GET  /api/model/default             configured default -> Model.Info|null
    POST /api/experimental/generate/text one-shot text generation (current)
    POST /api/experimental/generate     same, deprecated path (fallback)

The current path returns ``404`` on some 2.1.x builds while the deprecated path
still answers, so :func:`generate` tries the current path first and remembers
which one worked.

Model identifiers
-----------------
OpenCode addresses a model as ``{providerID, modelID}`` (the ``Model.Ref``
schema). This adapter exposes that pair as the single string
``"<providerID>/<modelID>"`` — e.g. ``opencode-go/mimo-v2.6-flash`` — so a model
name coming back from ``/models`` already carries everything needed to call it,
and OpenCode names can never be confused with Ollama tags.

Structured output
-----------------
The OpenCode one-shot endpoint accepts only ``prompt`` and ``model``: there is
no ``system`` field, no ``format``/JSON-schema constraint and no sampling
options. Callers must therefore fold the system prompt into the prompt (see
:func:`build_prompt`) and rely on prompt-level schema instructions plus the
existing salvage parser rather than grammar-constrained decoding.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import httpx

# --- configuration -----------------------------------------------------------
# Every value is read from the environment or the local service registration.
# Nothing here is a credential: there is deliberately no default password.
DEFAULT_SERVICE_FILE = Path(
    os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")
) / "opencode" / "service.json"

# Discovery must be quick: it runs on the request path before any generation.
DISCOVERY_TIMEOUT = 3.0

# Preferred model, namespaced "<providerID>/<modelID>". MiMo v2.6 Flash is the
# default because it is the model this project is developed against: cheap,
# fast and already proven to follow the engine's JSON schema instructions.
# Override per deployment with PSYCHO_OPENCODE_MODEL.
DEFAULT_MODEL_REF = os.getenv(
    "PSYCHO_OPENCODE_MODEL", "opencode-go/mimo-v2.6-flash"
).strip()

# Second choice when the default cannot finish in time. Measured against this
# engine's real prompt: MiMo v2.6 reasons extensively and can exceed 240s on
# the full JSON-tree request, while GLM-5.3 Flash completes the same prompt in
# ~30s. The chain in generate_with_fallback() therefore gives MiMo a short
# budget and then serves the answer from GLM rather than hanging the request.
# Override with PSYCHO_OPENCODE_FALLBACK_MODEL.
FALLBACK_MODEL_REF = os.getenv(
    "PSYCHO_OPENCODE_FALLBACK_MODEL", "opencode-go/glm-5.3-flash"
).strip()

# Generation budget per model attempt, in seconds. Kept deliberately short so
# the chain reaches its fallback quickly; raise it only if you have measured
# that the default model needs longer on your own prompts.
GENERATION_TIMEOUT = float(os.getenv("PSYCHO_OPENCODE_TIMEOUT", "60"))

# One-shot generation paths, newest first. The current path 404s on some builds.
_GENERATE_PATHS = (
    "/api/experimental/generate/text",
    "/api/experimental/generate",
)

# Which of _GENERATE_PATHS this server actually serves, once known. Avoids a
# guaranteed 404 on every call against builds that only expose the old path.
_working_path: Optional[str] = None


class OpenCodeError(RuntimeError):
    """Raised when the OpenCode service rejects or fails a request.

    Carries the HTTP status (``None`` when the service could not be reached at
    all) so callers can tell "not installed" from "configured but erroring".
    """

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


# --- discovery ---------------------------------------------------------------

def _service_file() -> Path:
    """Path of the OpenCode service registration file, honouring overrides."""
    override = os.getenv("OPENCODE_SERVICE_FILE")
    return Path(override) if override else DEFAULT_SERVICE_FILE


def read_service() -> Dict[str, str]:
    """Return ``{"url", "password"}`` for the local OpenCode service.

    Resolution order:

    1. ``OPENCODE_SERVICE_URL`` (+ optional ``OPENCODE_SERVICE_PASSWORD``) —
       explicit override for remote or containerised deployments.
    2. The OpenCode registration file written by the service itself.

    Returns an empty dict when neither source yields a URL, which callers read
    as "OpenCode not configured". The password is returned only so it can be
    used in an Authorization header; it is never logged.
    """
    url = (os.getenv("OPENCODE_SERVICE_URL") or "").strip().rstrip("/")
    if url:
        return {"url": url, "password": os.getenv("OPENCODE_SERVICE_PASSWORD", "")}

    path = _service_file()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    url = str(raw.get("url") or "").strip().rstrip("/")
    if not url:
        return {}
    return {"url": url, "password": str(raw.get("password") or "")}


def _headers(service: Dict[str, str]) -> Dict[str, str]:
    """HTTP Basic header for the service.

    OpenCode authenticates local clients as user ``opencode`` with the service
    password. The value is built in memory and never written anywhere.
    """
    password = service.get("password", "")
    if not password:
        return {}
    token = base64.b64encode(f"opencode:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _error_from(response: httpx.Response) -> OpenCodeError:
    """Build a readable error from an OpenCode JSON error envelope."""
    try:
        body = response.json()
        message = body.get("message") or body.get("_tag") or "request failed"
    except (ValueError, AttributeError):
        message = (response.text or "request failed")[:300]
    return OpenCodeError(f"OpenCode HTTP {response.status_code}: {message}",
                         status=response.status_code)


# --- liveness ----------------------------------------------------------------

def is_available() -> bool:
    """True when a healthy OpenCode service answers ``GET /api/info``."""
    return _info() is not None


def _info() -> Optional[dict]:
    service = read_service()
    if not service.get("url"):
        return None
    try:
        resp = httpx.get(
            f"{service['url']}/api/info",
            headers=_headers(service),
            timeout=DISCOVERY_TIMEOUT,
        )
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) and "version" in data else None


def service_summary() -> Dict[str, object]:
    """Non-sensitive description of the configured service, for diagnostics.

    Exposes only ``available``, ``url`` and ``version``. The password is
    intentionally absent: this value is safe to log or return over the API.
    """
    info = _info()
    return {
        "available": info is not None,
        "url": (read_service().get("url") or None) if info else None,
        "version": (info or {}).get("version"),
    }


# --- catalogue ---------------------------------------------------------------

def list_models() -> List[Dict[str, object]]:
    """Enabled chat models from the OpenCode catalogue.

    Each entry is ``{"id", "modelID", "providerID", "name", "status"}`` where
    ``id`` is the namespaced ``"<providerID>/<modelID>"`` reference used
    everywhere else in the app. Disabled models are dropped; duplicates that
    the catalogue can contain (same model published twice) collapse to one.
    """
    service = read_service()
    if not service.get("url"):
        return []
    try:
        resp = httpx.get(
            f"{service['url']}/api/model",
            headers=_headers(service),
            timeout=DISCOVERY_TIMEOUT,
        )
    except httpx.HTTPError:
        return []
    if resp.status_code != 200:
        return []
    try:
        payload = resp.json()
    except ValueError:
        return []
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []

    seen: set = set()
    models: List[Dict[str, object]] = []
    for entry in data:
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        provider = str(entry.get("providerID") or "")
        model_id = str(entry.get("modelID") or entry.get("id") or "")
        if not provider or not model_id:
            continue
        ref = f"{provider}/{model_id}"
        if ref in seen:
            continue
        seen.add(ref)
        models.append({
            "id": ref,
            "modelID": model_id,
            "providerID": provider,
            "name": str(entry.get("name") or model_id),
            "status": str(entry.get("status") or "active"),
        })
    return models


def model_ids() -> List[str]:
    """Namespaced identifiers only — the form ``/models`` returns to clients."""
    return [m["id"] for m in list_models()]


def default_model() -> Optional[str]:
    """Best model to use, or ``None`` when OpenCode has no catalogue.

    Preference order:

    1. ``PSYCHO_OPENCODE_MODEL`` / :data:`DEFAULT_MODEL_REF` when that model is
       present in the catalogue — this keeps the engine on the model it was
       tuned against instead of silently following whatever the machine's
       OpenCode default happens to be.
    2. The model OpenCode itself is configured as default.
    3. The first enabled catalogue entry.

    A reference that is configured but absent from the catalogue is ignored
    rather than returned, so callers never forward a model the provider would
    reject.
    """
    models = list_models()
    if not models:
        return None

    known = {m["id"] for m in models}
    if DEFAULT_MODEL_REF in known:
        return DEFAULT_MODEL_REF

    service = read_service()
    try:
        resp = httpx.get(
            f"{service['url']}/api/model/default",
            headers=_headers(service),
            timeout=DISCOVERY_TIMEOUT,
        )
    except httpx.HTTPError:
        resp = None
    if resp is not None and resp.status_code == 200:
        try:
            entry = resp.json().get("data")
        except (ValueError, AttributeError):
            entry = None
        if isinstance(entry, dict):
            provider = str(entry.get("providerID") or "")
            model_id = str(entry.get("modelID") or entry.get("id") or "")
            ref = f"{provider}/{model_id}" if provider and model_id else ""
            if ref in known:
                return ref

    return str(models[0]["id"])


def resolve(model_ref: str) -> Optional[Tuple[str, str]]:
    """Split ``"<providerID>/<modelID>"`` into its two components.

    Returns ``None`` when the reference is malformed or names a model that is
    not in the current catalogue, so a stale client request fails loudly
    instead of being forwarded to the provider and rejected there.
    """
    if not model_ref or "/" not in model_ref:
        return None
    provider, _, model_id = model_ref.partition("/")
    if not provider or not model_id:
        return None
    known = {m["id"] for m in list_models()}
    if model_ref not in known:
        return None
    return provider, model_id


# --- generation ---------------------------------------------------------------

def build_prompt(system_prompt: str, user_message: str) -> str:
    """Fold a system prompt into a single instruction block.

    The OpenCode one-shot endpoint has no ``system`` field, so the two roles
    are concatenated with an explicit boundary the model can follow, keeping
    the original ordering (instructions first, task second).
    """
    system = (system_prompt or "").strip()
    user = (user_message or "").strip()
    if not system:
        return user
    if not user:
        return system
    return f"{system}\n\n===\n\n{user}"


def _post_generate(service: Dict[str, str], path: str, body: dict,
                   timeout: float) -> httpx.Response:
    return httpx.post(
        f"{service['url']}{path}",
        headers={**_headers(service), "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )


async def generate(prompt: str, model_ref: Optional[str] = None,
                   timeout: Optional[float] = None) -> str:
    """Run one-shot text generation and return the raw model output.

    ``model_ref`` is the namespaced ``"<providerID>/<modelID>"`` string; when it
    is ``None`` or unresolvable the service's configured default is used.

    Raises :class:`OpenCodeError` for any failure. Callers are expected to
    treat that as "backend unavailable" and fall back rather than surface it.
    """
    service = read_service()
    if not service.get("url"):
        raise OpenCodeError("OpenCode service is not configured")

    body: Dict[str, object] = {"prompt": prompt}
    if model_ref:
        resolved = resolve(model_ref)
        if resolved is None:
            raise OpenCodeError(f"Unknown OpenCode model: {model_ref}", status=404)
        provider, model_id = resolved
        body["model"] = {"id": model_id, "providerID": provider}

    global _working_path
    paths = (_working_path,) if _working_path else _GENERATE_PATHS
    last_error: Optional[OpenCodeError] = None

    for path in paths:
        try:
            resp = await _post_async(service, path, body,
                                     GENERATION_TIMEOUT if timeout is None else timeout)
        except httpx.HTTPError as exc:
            raise OpenCodeError(f"OpenCode unreachable: {exc}") from exc

        if resp.status_code == 404 and _working_path is None and path != _GENERATE_PATHS[-1]:
            # This build does not serve the current path; try the older one.
            last_error = _error_from(resp)
            continue
        if resp.status_code != 200:
            raise _error_from(resp)

        _working_path = path
        try:
            text = resp.json()["data"]["text"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OpenCodeError(f"Malformed generation response: {exc}",
                                status=resp.status_code) from exc
        if not isinstance(text, str):
            raise OpenCodeError("Generation response 'text' is not a string",
                                status=resp.status_code)
        return text

    raise last_error or OpenCodeError("No generation endpoint available")


async def _post_async(service: Dict[str, str], path: str, body: dict,
                      timeout: float) -> httpx.Response:
    """POST helper used by :func:`generate` (async, so it never blocks the loop)."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await client.post(
            f"{service['url']}{path}",
            headers={**_headers(service), "Content-Type": "application/json"},
            json=body,
        )


# --- fallback chain -----------------------------------------------------------

def model_candidates(
    explicit: Union[str, Sequence[str], None] = None,
) -> List[str]:
    """Ordered model references to try for one generation.

    Three call shapes, all de-duplicated while preserving order:

    * ``None`` — the configured default followed by the configured fallback.
    * a string — that model first, then the fallback, so a requested model
      that times out still yields an answer.
    * a list — treated as the caller's *complete* chain, used as-is. The
      implicit fallback is not appended because a caller that spelled out an
      exact sequence (as ``generate_with_fallback`` does after
      :func:`model_candidates` has already built it) must not have candidates
      injected behind its back.

    The fallback matters because the engine promises to always return a
    forecast: a slow default must degrade into a fast answer rather than a
    hung request. Substitutions are logged by the caller and reported through
    ``model_used``, so nothing happens silently.
    """
    if explicit is None:
        head: List[str] = [DEFAULT_MODEL_REF]
        append_fallback = True
    elif isinstance(explicit, str):
        head = [explicit]
        append_fallback = True
    else:
        head = list(explicit)
        append_fallback = False

    refs = [*head, FALLBACK_MODEL_REF] if append_fallback else head

    chain: List[str] = []
    for ref in refs:
        ref = (ref or "").strip()
        if ref and ref not in chain:
            chain.append(ref)
    return chain


async def generate_with_fallback(
    prompt: str,
    model_refs: Optional[List[str]] = None,
    timeout: Optional[float] = None,
) -> Tuple[str, str]:
    """Generate with the model chain, returning ``(text, model_used)``.

    Each candidate gets one attempt with the per-attempt :data:`GENERATION_TIMEOUT`
    budget. Any failure — timeout, quota, unknown model, malformed output —
    advances to the next candidate, so a slow default degrades into a fast
    answer instead of a hung request. This is what makes MiMo v2.6 usable as
    the default: it is tried first, and GLM-5.3 Flash answers when MiMo's
    reasoning runs long.

    Raises :class:`OpenCodeError` only when the service is unconfigured (no
    candidate could ever succeed) or when every candidate has failed; the
    latter aggregates the per-model reasons for diagnosis.
    """
    if not read_service().get("url"):
        raise OpenCodeError("OpenCode service is not configured")

    candidates = model_candidates(model_refs)
    if not candidates:
        raise OpenCodeError("No OpenCode model candidates configured")

    failures: List[str] = []
    for ref in candidates:
        try:
            text = await generate(prompt, model_ref=ref, timeout=timeout)
        except OpenCodeError as exc:
            failures.append(f"{ref} -> {exc}")
            continue
        return text, ref

    raise OpenCodeError(
        f"All OpenCode models failed ({len(candidates)}): "
        + " | ".join(failures)
    )


def reset_path_cache() -> None:
    """Forget which generate path worked (used by tests after a mock change)."""
    global _working_path
    _working_path = None
