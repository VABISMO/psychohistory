"""Local Ollama backend (ROADMAP section F).

Counterpart to :mod:`opencode_provider`: that module talks to online models
through the local OpenCode service, this one talks to models pulled onto this
machine. Both are reached through the interface in :mod:`llm`, so callers never
branch on which backend they are using.

Ollama-specific concerns live here rather than in the predictor:

* **Model discovery** — ``GET /api/tags`` returns bare tags (``llama3``,
  ``gemma4:latest``), which is why an OpenCode identifier is namespaced
  ``provider/model``: the two namespaces must never be confusable.
* **RAM policy** — CPU boxes cannot hold two large models at once, so before a
  call any *other* resident model is unloaded (``PSYCHO_SINGLE_MODEL``). OpenCode
  runs off-machine and needs none of this.
* **Sampling** — this is the only backend that accepts a JSON *schema* in
  ``format`` (grammar-constrained decoding); OpenCode's one-shot API does not.

Credential policy: none. Ollama is unauthenticated on the local network, which
is why ``OLLAMA_HOST`` defaults to localhost and nothing here stores a secret.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import httpx

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Default and preferred local tags. Kept as an ordered preference list rather
# than a single name so a machine that pulled a different variant still works.
DEFAULT_MODEL = os.getenv("PSYCHO_OLLAMA_MODEL", "llama3")
PREFERRED_MODELS = ["llama3", "llama3:latest", "llama3.1", "gemma4:latest", "gemma4"]

# How long a model stays resident after a request. On a RAM-constrained box
# (CPU inference, 15 GB) keeping several large models alive at once causes swap
# thrashing, so a short default is used. PSYCHO_KEEP_ALIVE accepts Ollama's own
# syntax ("30s", "5m", "-1" forever, "0" unload immediately).
KEEP_ALIVE = os.getenv("PSYCHO_KEEP_ALIVE", "5m")

# When true (default), unload every other resident model before a call so only
# one is ever held in RAM. Disable with PSYCHO_SINGLE_MODEL=0.
SINGLE_MODEL = os.getenv("PSYCHO_SINGLE_MODEL", "1").lower() not in ("0", "false", "no", "off")

# Discovery is on the request path, so it must fail fast when Ollama is down.
DISCOVERY_TIMEOUT = 5.0

# Sampling defaults for a full prediction. The search layer overrides these for
# its short query-generation calls.
DEFAULT_OPTIONS: Dict[str, object] = {
    "temperature": 0.7,
    "num_ctx": 4096,
    "num_thread": 12,
}


class OllamaError(RuntimeError):
    """Raised when Ollama rejects or fails a request."""


def is_available() -> bool:
    """True when the local Ollama daemon answers ``GET /api/tags``."""
    return bool(list_models())


def list_models() -> List[str]:
    """Model tags advertised by the local daemon (empty when unreachable)."""
    try:
        resp = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=DISCOVERY_TIMEOUT)
        if resp.status_code == 200:
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def default_model(available: Optional[List[str]] = None) -> Optional[str]:
    """First preferred local tag that is actually installed."""
    installed = list(available) if available is not None else list_models()
    if not installed:
        return None
    for pref in PREFERRED_MODELS:
        if pref in installed:
            return pref
    # No curated tag present: take anything that is not obviously a specialised
    # variant, mirroring the old _pick_model() behaviour.
    for tag in installed:
        if "mimo" not in tag:
            return tag
    return installed[0]


def claims(model: str) -> bool:
    """Ollama is the catch-all backend: it claims anything unclaimed elsewhere."""
    return True


def resident_models() -> List[str]:
    """Tags Ollama currently holds in memory (``GET /api/ps``)."""
    try:
        resp = httpx.get(f"{OLLAMA_HOST}/api/ps", timeout=DISCOVERY_TIMEOUT)
        if resp.status_code == 200:
            return [
                str(m.get("name") or m.get("model") or "")
                for m in resp.json().get("models", [])
                if m.get("name") or m.get("model")
            ]
    except Exception:
        pass
    return []


def unload_other_models(target: str) -> None:
    """Free RAM by unloading every resident model except ``target``.

    On a RAM-bound box, switching models otherwise leaves *both* resident until
    their keep-alive expires, which thrashes swap. Best-effort: failures are
    swallowed. No-op when PSYCHO_SINGLE_MODEL=0.
    """
    if not SINGLE_MODEL:
        return
    base = (target or "").split(":")[0]
    for name in resident_models():
        if name == target or name.split(":")[0] == base:
            continue
        try:
            httpx.post(
                f"{OLLAMA_HOST}/api/generate",
                json={"model": name, "prompt": "", "keep_alive": 0},
                timeout=DISCOVERY_TIMEOUT,
            )
        except Exception as e:
            print(f"[PREDICT] Could not unload {name} ({type(e).__name__})")


async def generate(
    prompt: str,
    model: str,
    *,
    system: Optional[str] = None,
    output_format: object = "json",
    options: Optional[Dict[str, object]] = None,
    timeout: float = 600.0,
) -> str:
    """Run one completion and return the raw model output.

    ``output_format`` is Ollama's grammar constraint: ``None`` for free text,
    the string ``"json"``, or a JSON schema object. Callers that need
    structured output pass the schema from :mod:`schema`; OpenCode cannot
    honour it at all, which is why its side of :mod:`llm` ignores this argument
    and puts the schema in the prompt instead.
    """
    payload: Dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": KEEP_ALIVE,
        "options": {**DEFAULT_OPTIONS, **(options or {})},
    }
    if system:
        payload["system"] = system
    if output_format is not None:
        payload["format"] = output_format
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{OLLAMA_HOST}/api/generate", json=payload)
            resp.raise_for_status()
            return str(resp.json().get("response", "{}"))
    except httpx.HTTPError as exc:
        raise OllamaError(f"Ollama unreachable: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise OllamaError(f"Malformed Ollama response: {exc}") from exc
