"""Inference backends behind one interface (ROADMAP section F).

Why this exists
---------------
Before this module the backend was an assumption scattered through the code:
``predictor`` routed with ``if _is_opencode_model(...)`` in four places, and
``search`` kept its own private Ollama call that ignored ``PSYCHO_LLM_PROVIDER``
entirely — so query generation silently degraded to a naive fallback whenever
Ollama was down even with OpenCode perfectly healthy.

Here the backend is a choice. Two modules implement the same small surface
(:mod:`opencode_provider` and :mod:`ollama_provider`), and this module owns
three things neither of them should:

1. **Registration order** — which backends are live, driven by
   ``PSYCHO_LLM_PROVIDER`` (``opencode`` default, ``ollama``, ``auto``).
2. **Routing** — which backend owns a given model identifier.
3. **Model choice** — one place that decides the default, so the API request
   default, the UI dropdown and the search layer cannot drift apart.

Model identifiers
-----------------
OpenCode addresses a model as ``"<providerID>/<modelID>"`` (``opencode-go/
mimo-v2.6-flash``); Ollama uses bare tags (``llama3``). OpenCode therefore gets
*first refusal* on an identifier — it only claims ids present in its own
catalogue — and Ollama claims whatever is left, because its tags are
unnamespaced and it cannot distinguish "not mine" from "mine but not yet
listed".

Credential policy: none. Both adapters read their configuration from the
environment or from files the backend itself writes; no secret lives here.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from . import ollama_provider, opencode_provider

# Which inference backends serve a request:
#
#   opencode  (default) OpenCode first, Ollama as fallback — the online models
#                      the machine is configured with, no credentials in this
#                      repo.
#   ollama              Local Ollama only; restores the original behaviour.
#   auto                Alias of "opencode" (both registered, OpenCode first).
PROVIDER_MODE = os.getenv("PSYCHO_LLM_PROVIDER", "opencode").strip().lower()

# OpenCode identifiers discovered on the last catalogue refresh. Consulted by
# claims() so routing a call never needs a synchronous network round trip.
_opencode_ids: set = set()


class LLMError(RuntimeError):
    """Raised when no registered backend could produce a completion."""


# --- registration ------------------------------------------------------------

def _uses_opencode() -> bool:
    return PROVIDER_MODE in ("opencode", "auto")


def _uses_ollama() -> bool:
    # Ollama is always registered as well unless the mode pins OpenCode alone;
    # keeping it means a machine without OpenCode still forecasts.
    return PROVIDER_MODE in ("opencode", "auto", "ollama")


def mode() -> str:
    """The configured provider mode, for diagnostics."""
    return PROVIDER_MODE


# --- catalogue ---------------------------------------------------------------

def refresh() -> List[str]:
    """Re-query every registered backend and return the combined catalogue.

    Refreshes the OpenCode id cache as a side effect, which is what lets
    :func:`claims` answer without hitting the network. Failures are swallowed:
    an unreachable backend simply contributes nothing, and an empty overall
    result is what triggers the mathematical fallback upstream.
    """
    global _opencode_ids

    ids: List[str] = []
    if _uses_opencode():
        try:
            ids = list(opencode_provider.model_ids())
        except Exception:
            ids = []
    _opencode_ids = set(ids)

    if _uses_ollama():
        try:
            ids = ids + ollama_provider.list_models()
        except Exception:
            pass
    return ids


def available_models() -> List[str]:
    """Combined catalogue from every registered backend, OpenCode first."""
    return refresh()


def _claims_opencode(model: str) -> bool:
    """OpenCode claims only ids it actually lists — a positive match."""
    return bool(model) and model in _opencode_ids


def is_opencode_model(model: str) -> bool:
    """True when ``model`` must be served by the OpenCode service.

    A cache miss is not treated as "Ollama": an id shaped like an OpenCode
    reference is confirmed against the live catalogue, because silently routing
    it to Ollama would surface a confusing connection error instead of the
    intended call. The answer is cached, so each distinct model costs at most
    one extra round trip.
    """
    if not model or PROVIDER_MODE == "ollama":
        return False
    if _claims_opencode(model):
        return True
    if "/" not in model:
        return False
    try:
        if opencode_provider.resolve(model) is not None:
            _opencode_ids.add(model)
            return True
    except Exception:
        pass
    return False


def owns(model: str) -> str:
    """Name of the backend that should serve ``model`` ("opencode"/"ollama")."""
    return "opencode" if is_opencode_model(model) else "ollama"


def backend_status() -> Dict[str, bool]:
    """Which registered backends answer right now.

    Backs GET /health so a probe can tell "process is up" from "able to
    forecast", without the API layer reaching into either adapter's internals.
    An unreachable backend reports False rather than raising: this is a
    diagnostic, and one dead backend must not take the health check down.
    """
    status = {"opencode": False, "ollama": False}
    if _uses_opencode():
        try:
            status["opencode"] = bool(opencode_provider.is_available())
        except Exception:
            pass
    if _uses_ollama():
        try:
            status["ollama"] = bool(ollama_provider.is_available())
        except Exception:
            pass
    return status


# --- model choice ------------------------------------------------------------

def default_model(available: Optional[List[str]] = None) -> Optional[str]:
    """The model to use when the caller did not ask for a specific one.

    OpenCode's configured default wins whenever OpenCode is in play — that
    pins the model the engine was tuned against instead of following whatever
    the machine happens to have — then the local Ollama preference list.
    """
    pool = list(available) if available is not None else refresh()
    if not pool:
        return None

    if _uses_opencode():
        configured = opencode_provider.DEFAULT_MODEL_REF
        if configured in pool:
            return configured
        for ref in pool:
            if ref in _opencode_ids:
                return ref

    if _uses_ollama():
        local = ollama_provider.default_model(
            [m for m in pool if m not in _opencode_ids]
        )
        if local:
            return local

    return pool[0]


def pick_model(available: Optional[List[str]] = None) -> str:
    """Choose the model for a prediction; never returns empty.

    Falls back to Ollama's default tag, then to the literal ``llama3``
    placeholder, so a caller always gets a usable identifier even when no
    backend is reachable (the caller decides what to do with it).
    """
    pool = list(available) if available is not None else refresh()
    chosen = default_model(pool)
    return chosen or ollama_provider.DEFAULT_MODEL


# --- generation --------------------------------------------------------------

async def generate(
    prompt: str,
    model: Optional[str] = None,
    *,
    system: Optional[str] = None,
    output_format: Optional[object] = None,
    options: Optional[Dict[str, object]] = None,
    timeout: Optional[float] = None,
    probe_timeout: Optional[float] = None,
    tree_nodes: Optional[int] = None,
) -> Tuple[str, str]:
    """Run one completion, returning ``(text, model_used)``.

    ``model_used`` can differ from what was asked for: OpenCode runs a chain in
    which the configured default is probed briefly and the fallback answers if
    it runs long, so the result must report the model that actually replied.

    ``tree_nodes`` sizes the budget when the caller is producing a whole tree —
    a depth-4 forecast is ~120 events and several thousand tokens, far past the
    per-call default. Keeping it here means the caller never has to know which
    backend has a timeout quirk.

    Raises :class:`LLMError` when no registered backend can serve the request.
    """
    target = model or default_model()

    if target and is_opencode_model(target):
        # OpenCode's one-shot API has no system field: fold the two roles into
        # a single instruction block before sending, preserving the original
        # order (instructions first, task second).
        instruction = opencode_provider.build_prompt(system, prompt)
        # A slow default gets only a short probe so it cannot spend the whole
        # tree-sized budget and leave the fallback none.
        # Sized from measurement, not guesswork: GLM-5.3 needed ~335s to emit a
        # 120-event tree while the old 3s/node budget allowed 360s — five
        # seconds of margin, which is why runs were failing and dropping to the
        # mathematical model. 5s/node gives real headroom without letting a
        # stalled provider hold the request open indefinitely.
        budget = timeout
        if budget is None:
            nodes = tree_nodes or 12
            budget = max(opencode_provider.GENERATION_TIMEOUT, nodes * 5)
        try:
            text, answered = await opencode_provider.generate_with_fallback(
                instruction,
                model_refs=opencode_provider.model_candidates(target),
                timeout=budget,
                probe_timeout=(
                    opencode_provider.GENERATION_TIMEOUT
                    if probe_timeout is None else probe_timeout
                ),
            )
        except opencode_provider.OpenCodeError as exc:
            raise LLMError(str(exc)) from exc
        return text, answered

    if target:
        try:
            text = await ollama_provider.generate(
                prompt,
                target,
                system=system,
                output_format=output_format,
                options=options,
                timeout=timeout or 600.0,
            )
        except ollama_provider.OllamaError as exc:
            raise LLMError(str(exc)) from exc
        return text, target

    raise LLMError("No inference backend is available")
