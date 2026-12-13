"""Endpoint tests for the HTTP surface (main.py).

The routes are plain functions, so they are called directly instead of through
a TestClient: faster, and no server is needed. Anything that would reach the
network is monkeypatched so the suite stays offline and deterministic.

Run:  backend/venv/bin/python -m pytest backend/tests/test_api.py
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from psychohistory import main
from psychohistory.services import llm


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

def test_health_reports_both_backends(monkeypatch):
    monkeypatch.setattr(llm, "backend_status",
                        lambda: {"opencode": True, "ollama": True})

    body = main.health()
    assert body["status"] == "online"
    assert body["ready"] is True
    assert body["backends"] == {"opencode": True, "ollama": True}


def test_health_is_not_ready_when_no_backend_answers(monkeypatch):
    monkeypatch.setattr(llm, "backend_status",
                        lambda: {"opencode": False, "ollama": False})

    body = main.health()
    # "online" describes the process, "ready" describes its ability to
    # forecast: a probe must be able to tell those apart.
    assert body["status"] == "online"
    assert body["ready"] is False
    assert body["backends"] == {"opencode": False, "ollama": False}


def test_backend_status_never_raises_when_a_backend_is_broken(monkeypatch):
    def _raise():
        raise RuntimeError("boom")

    monkeypatch.setattr(llm.opencode_provider, "is_available", _raise)
    monkeypatch.setattr(llm.ollama_provider, "is_available", lambda: True)

    # One dead backend must not take the health check with it.
    assert llm.backend_status() == {"opencode": False, "ollama": True}


def test_backend_status_reports_false_when_disabled_by_mode(monkeypatch):
    monkeypatch.setattr(llm, "PROVIDER_MODE", "ollama")
    monkeypatch.setattr(llm.opencode_provider, "is_available", lambda: True)
    monkeypatch.setattr(llm.ollama_provider, "is_available", lambda: True)

    # Ollama-only deployments must not claim an OpenCode backend is present.
    status = llm.backend_status()
    assert status["opencode"] is False
    assert status["ollama"] is True


# ---------------------------------------------------------------------------
# GET /v1/models  (OpenAI-shaped discovery)
# ---------------------------------------------------------------------------

def test_v1_models_is_an_openai_list(monkeypatch):
    monkeypatch.setattr(llm, "available_models",
                        lambda: ["opencode-go/mimo-v2.6-flash", "llama3"])

    body = main.openai_models()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == [
        "opencode-go/mimo-v2.6-flash", "llama3"
    ]
    assert all(m["object"] == "model" for m in body["data"])


def test_v1_models_tags_the_owning_provider(monkeypatch):
    monkeypatch.setattr(llm, "available_models",
                        lambda: ["opencode-go/mimo-v2.6-flash", "llama3:latest"])

    owners = {m["id"]: m["owned_by"] for m in main.openai_models()["data"]}
    # A namespaced id names its provider; an Ollama tag has no provider prefix.
    assert owners["opencode-go/mimo-v2.6-flash"] == "opencode-go"
    assert owners["llama3:latest"] == "ollama"


def test_v1_models_is_empty_not_an_error_when_nothing_is_up(monkeypatch):
    monkeypatch.setattr(llm, "available_models", lambda: [])
    assert main.openai_models() == {"object": "list", "data": []}


# ---------------------------------------------------------------------------
# POST /v1/chat/completions  (explicit refusal)
# ---------------------------------------------------------------------------

def test_chat_completions_refuses_with_an_explanation():
    resp = main.openai_chat_not_supported()
    assert resp.status_code == 501

    body = json.loads(resp.body)
    assert body["error"]["type"] == "not_implemented"
    # A client that discovered us via /v1/models must be told where to go.
    assert "/predict" in body["error"]["message"]


if __name__ == "__main__":
    # Delegates to pytest: several of these tests need the monkeypatch fixture,
    # which a hand-rolled runner cannot supply.
    raise SystemExit(pytest.main([__file__, "-q"]))
