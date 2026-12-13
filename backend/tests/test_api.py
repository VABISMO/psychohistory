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


def test_version_is_consistent_across_sources():
    """The version and the test count are written in several places; drift
    between them is invisible.

    Both have gone stale before — package.json sat at 0.1.0 while the
    whitepaper said 1.0, and the README reported 308 tests when there were
    322. Nothing else checks, so this does.
    """
    import json
    import re
    from pathlib import Path

    from psychohistory import __version__

    root = Path(__file__).resolve().parent.parent.parent
    backend = root / "backend"

    package = json.loads((root / "frontend" / "package.json").read_text())
    assert package["version"] == __version__, (
        f"package.json {package['version']} != {__version__}"
    )

    # The CLI is published to PyPI under its own pyproject; it must carry the
    # same number or `pip install psychohistory-cli` and the API disagree.
    cli_pyproject = (root / "cli" / "pyproject.toml").read_text()
    cli_version = re.search(r'^version\s*=\s*"([^"]+)"', cli_pyproject, re.M)
    assert cli_version, "cli/pyproject.toml has no version"
    assert cli_version.group(1) == __version__, (
        f"cli/pyproject.toml {cli_version.group(1)} != {__version__}"
    )
    cli_init = (root / "cli" / "src" / "psychohistory_cli" / "__init__.py").read_text()
    assert f'__version__ = "{__version__}"' in cli_init, (
        f"psychohistory_cli.__version__ != {__version__}"
    )

    changelog = (root / "CHANGELOG.md").read_text()
    assert re.search(rf"^## \[{re.escape(__version__)}\]", changelog, re.M), (
        f"CHANGELOG has no heading for {__version__}"
    )

    paper = (root / "frontend" / "src" / "app" / "paper" / "page.tsx").read_text()
    major_minor = ".".join(__version__.split(".")[:2])
    assert f"Version {major_minor}" in paper, (
        f"whitepaper does not state Version {major_minor}"
    )

    # Test count: every module must be counted, in the README and the
    # CHANGELOG alike. Adding a test without recounting is exactly how the
    # badge drifted to 308 while the suite had 322.
    n_tests = sum(
        len(re.findall(r"^def test_", (backend / "tests" / f).read_text(), re.M))
        for f in sorted((backend / "tests").glob("test_*.py"))
    )
    n_files = len(list((backend / "tests").glob("test_*.py")))
    readme = (root / "README.md").read_text()
    assert f"tests-{n_tests}-" in readme, f"README badge is not {n_tests}"
    assert f"**{n_tests} tests**" in readme, f"README prose is not {n_tests} tests"
    assert f"{n_tests} tests across {n_files} stdlib suites" in readme, (
        f"README structure is not {n_tests} across {n_files}"
    )
    assert f"- {n_tests} tests across {n_files} modules" in changelog, (
        f"CHANGELOG is not {n_tests} across {n_files}"
    )


if __name__ == "__main__":
    # Delegates to pytest: several of these tests need the monkeypatch fixture,
    # which a hand-rolled runner cannot supply.
    raise SystemExit(pytest.main([__file__, "-q"]))
