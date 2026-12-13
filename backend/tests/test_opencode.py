"""OpenCode backend adapter tests (ROADMAP section F).

Unit tests mock the HTTP layer so they run with no OpenCode service, no
network and no credentials. A single integration test exercises the real
service and skips itself cleanly when it is not running.

Run:  backend/venv/bin/python -m pytest backend/tests/test_opencode.py
"""
import asyncio
import base64
import json
import os
import sys

import httpx
import pytest

# The CI workflow runs each test file with a bare `python tests/test_x.py`
# rather than through pytest, so the package root has to be on sys.path here
# exactly as it is in every other test module.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from psychohistory.services import opencode_provider as oc

# Captured at import time, before any fixture rewrites the adapter's view of
# the filesystem, so the integration test can restore the genuine path.
_REAL_SERVICE_FILE = oc.DEFAULT_SERVICE_FILE


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _run(coro):
    """Run a coroutine without dragging asyncio.run into every assertion."""
    return asyncio.run(coro)


def _registration(tmp_path, url="http://127.0.0.1:9", password="secret"):
    """Write a fake service registration file and return its path."""
    reg = tmp_path / "service.json"
    reg.write_text(json.dumps({
        "id": "test",
        "url": url,
        "pid": 1,
        "version": "2.1.4",
        "password": password,
    }))
    return reg


def _model(provider, model_id, enabled=True, status="active"):
    """A catalogue entry shaped like the real ``Model.Info`` schema."""
    return {
        "id": model_id,
        "modelID": model_id,
        "providerID": provider,
        "name": model_id.upper(),
        "enabled": enabled,
        "status": status,
        "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
        "variants": [],
        "time": {"released": 0},
        "cost": [],
        "limit": {"context": 8192, "output": 4096},
    }


def _fake_get(payload):
    """Replacement for httpx.get that serves ``payload`` regardless of URL."""
    def fake(url, **kwargs):
        if isinstance(payload, Exception):
            raise payload
        return httpx.Response(200, json=payload)
    return fake


def _fake_post(responses):
    """Replacement for the adapter's async POST.

    Replays ``responses`` in order (repeating the last), recording each call
    in ``.calls``. An ``Exception`` element is raised instead of returned, so
    transport failures can be simulated too.
    """
    calls = []

    async def fake(service, path, body, timeout):
        calls.append({"path": path, "json": body, "url": service.get("url", "")})
        item = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    fake.calls = calls
    return fake


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Give every test its own registration file and a cold path cache."""
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", _registration(tmp_path))
    for var in ("OPENCODE_SERVICE_URL", "OPENCODE_SERVICE_PASSWORD",
                "OPENCODE_SERVICE_FILE"):
        monkeypatch.delenv(var, raising=False)
    oc.reset_path_cache()
    yield
    oc.reset_path_cache()


# ---------------------------------------------------------------------------
# discovery & credentials
# ---------------------------------------------------------------------------

def test_reads_registration_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_SERVICE_FILE",
                       str(_registration(tmp_path, url="http://h:1")))
    service = oc.read_service()
    assert service["url"] == "http://h:1"
    assert service["password"] == "secret"


def test_env_url_overrides_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_SERVICE_URL", "http://remote:4000/")
    monkeypatch.setenv("OPENCODE_SERVICE_PASSWORD", "envpw")
    service = oc.read_service()
    # Trailing slash is normalised so path joins never produce "//".
    assert service["url"] == "http://remote:4000"
    assert service["password"] == "envpw"


def test_missing_file_yields_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", tmp_path / "nope.json")
    assert oc.read_service() == {}


def test_malformed_file_yields_empty(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", bad)
    assert oc.read_service() == {}


def test_file_without_url_yields_empty(tmp_path, monkeypatch):
    reg = tmp_path / "nourl.json"
    reg.write_text(json.dumps({"password": "x"}))
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", reg)
    assert oc.read_service() == {}


def test_basic_auth_header_is_correct():
    token = base64.b64encode(b"opencode:pw").decode()
    assert oc._headers({"password": "pw"}) == {"Authorization": f"Basic {token}"}


def test_no_header_without_password():
    assert oc._headers({"password": ""}) == {}
    assert oc._headers({}) == {}


def test_service_summary_never_exposes_password(monkeypatch):
    monkeypatch.setattr(oc, "_info", lambda: {"version": "2.1.4", "pid": 1})
    summary = oc.service_summary()
    assert summary["available"] is True
    assert summary["version"] == "2.1.4"
    # The password must never appear anywhere in the public description.
    assert "password" not in json.dumps(summary)
    assert "secret" not in json.dumps(summary)


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------

def test_list_models_filters_disabled_and_dedupes(monkeypatch):
    payload = {"location": {"directory": "/x"}, "data": [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "mimo-v2.6-flash"),      # duplicate -> collapsed
        _model("opencode", "glm-5.4", enabled=False),   # disabled -> dropped
        _model("opencode", "flint-v1.1-free", status="beta"),
        {"providerID": "", "modelID": "orphan"},        # malformed -> dropped
    ]}
    monkeypatch.setattr(oc.httpx, "get", _fake_get(payload))
    models = oc.list_models()
    assert [m["id"] for m in models] == [
        "opencode-go/mimo-v2.6-flash",
        "opencode/flint-v1.1-free",
    ]
    assert models[1]["status"] == "beta"
    assert models[1]["providerID"] == "opencode"


def test_list_models_empty_when_unreachable(monkeypatch):
    monkeypatch.setattr(oc.httpx, "get", _fake_get(httpx.ConnectError("nope")))
    assert oc.list_models() == []
    assert oc.model_ids() == []


def test_list_models_non_200_is_empty(monkeypatch):
    monkeypatch.setattr(oc.httpx, "get", lambda *a, **k: httpx.Response(503))
    assert oc.list_models() == []


def test_list_models_unconfigured_makes_no_request(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(
        oc.httpx, "get",
        lambda *a, **k: pytest.fail("must not hit the network unconfigured"),
    )
    assert oc.list_models() == []


# ---------------------------------------------------------------------------
# default model (MiMo v2.6 preference)
# ---------------------------------------------------------------------------

def _catalogue(monkeypatch, models, default_entry=None):
    """Serve the catalogue on /api/model and an optional default on the other."""
    def fake(url, **kwargs):
        if url.endswith("/api/model/default"):
            body = {"data": default_entry} if default_entry is not None else {"data": None}
            return httpx.Response(200, json=body)
        return httpx.Response(200, json={"data": models})
    monkeypatch.setattr(oc.httpx, "get", fake)


def test_default_model_prefers_configured_mimo(monkeypatch):
    _catalogue(monkeypatch, [
        _model("opencode-go", "glm-5.4"),
        _model("opencode-go", "mimo-v2.6-flash"),
    ])
    # The service's own default is irrelevant while MiMo v2.6 is present:
    # PSYCHO_OPENCODE_MODEL pins the model the engine was tuned against.
    assert oc.default_model() == "opencode-go/mimo-v2.6-flash"


def test_default_model_falls_back_to_service_default(monkeypatch):
    _catalogue(
        monkeypatch,
        [_model("opencode-go", "glm-5.4")],
        default_entry=_model("opencode-go", "glm-5.4"),
    )
    assert oc.default_model() == "opencode-go/glm-5.4"


def test_default_model_ignores_service_default_missing_from_catalogue(monkeypatch):
    # Returning a model absent from the catalogue would make the caller
    # forward an id the provider is guaranteed to reject.
    _catalogue(
        monkeypatch,
        [_model("opencode-go", "glm-5.4")],
        default_entry=_model("opencode-go", "ghost-model"),
    )
    assert oc.default_model() == "opencode-go/glm-5.4"


def test_default_model_none_without_catalogue(monkeypatch):
    _catalogue(monkeypatch, [])
    assert oc.default_model() is None


def test_default_model_env_override(monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_MODEL_REF", "opencode/other-model")
    _catalogue(monkeypatch, [
        _model("opencode", "other-model"),
        _model("opencode-go", "mimo-v2.6-flash"),
    ])
    assert oc.default_model() == "opencode/other-model"


def test_default_model_absent_override_does_not_break(monkeypatch):
    # Configured model not installed -> fall through to the service default.
    monkeypatch.setattr(oc, "DEFAULT_MODEL_REF", "opencode/not-installed")
    _catalogue(
        monkeypatch,
        [_model("opencode-go", "glm-5.4")],
        default_entry=_model("opencode-go", "glm-5.4"),
    )
    assert oc.default_model() == "opencode-go/glm-5.4"


# ---------------------------------------------------------------------------
# model resolution
# ---------------------------------------------------------------------------

def test_resolve_valid_reference(monkeypatch):
    _catalogue(monkeypatch, [_model("opencode-go", "mimo-v2.6-flash")])
    assert oc.resolve("opencode-go/mimo-v2.6-flash") == ("opencode-go", "mimo-v2.6-flash")


def test_resolve_rejects_unknown_model(monkeypatch):
    _catalogue(monkeypatch, [_model("opencode-go", "mimo-v2.6-flash")])
    assert oc.resolve("opencode-go/ghost") is None


def test_resolve_rejects_malformed_reference(monkeypatch):
    _catalogue(monkeypatch, [_model("opencode-go", "mimo-v2.6-flash")])
    assert oc.resolve("") is None
    assert oc.resolve("no-slash") is None
    assert oc.resolve("/leading") is None
    assert oc.resolve("trailing/") is None


# ---------------------------------------------------------------------------
# prompt folding
# ---------------------------------------------------------------------------

def test_build_prompt_folds_system_first():
    out = oc.build_prompt("SYSTEM RULES", "USER TASK")
    assert out == "SYSTEM RULES\n\n===\n\nUSER TASK"
    assert out.index("SYSTEM RULES") < out.index("USER TASK")


def test_build_prompt_handles_empty_sides():
    assert oc.build_prompt("", "only user") == "only user"
    assert oc.build_prompt("only system", "") == "only system"
    assert oc.build_prompt("", "") == ""


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

def test_generate_returns_text_and_uses_current_path(monkeypatch):
    fake = _fake_post([httpx.Response(200, json={"data": {"text": "HELLO"}})])
    monkeypatch.setattr(oc, "_post_async", fake)
    assert _run(oc.generate("hi")) == "HELLO"
    assert oc._working_path == "/api/experimental/generate/text"


def test_generate_falls_back_to_deprecated_path(monkeypatch):
    """A 404 on the current path must retry the older one and remember it."""
    fake = _fake_post([
        httpx.Response(404, json={"_tag": "NotFoundError"}),
        httpx.Response(200, json={"data": {"text": "OK"}}),
    ])
    monkeypatch.setattr(oc, "_post_async", fake)

    assert _run(oc.generate("hi")) == "OK"
    assert oc._working_path == "/api/experimental/generate"
    assert [c["path"] for c in fake.calls] == [
        "/api/experimental/generate/text",
        "/api/experimental/generate",
    ]

    # A second call must skip the path that 404'd.
    assert _run(oc.generate("again")) == "OK"
    assert len(fake.calls) == 3


def test_generate_sends_model_ref_as_model_object(monkeypatch):
    _catalogue(monkeypatch, [_model("opencode-go", "mimo-v2.6-flash")])
    fake = _fake_post([httpx.Response(200, json={"data": {"text": "X"}})])
    monkeypatch.setattr(oc, "_post_async", fake)

    _run(oc.generate("hi", model_ref="opencode-go/mimo-v2.6-flash"))

    sent = fake.calls[0]["json"]
    assert sent["prompt"] == "hi"
    assert sent["model"] == {"id": "mimo-v2.6-flash", "providerID": "opencode-go"}


def test_generate_omits_model_when_none(monkeypatch):
    fake = _fake_post([httpx.Response(200, json={"data": {"text": "X"}})])
    monkeypatch.setattr(oc, "_post_async", fake)
    _run(oc.generate("hi"))
    assert "model" not in fake.calls[0]["json"]


def test_generate_rejects_unknown_model_without_request(monkeypatch):
    _catalogue(monkeypatch, [_model("opencode-go", "mimo-v2.6-flash")])
    monkeypatch.setattr(
        oc, "_post_async",
        lambda *a, **k: pytest.fail("must not forward an unknown model"),
    )
    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate("hi", model_ref="opencode-go/ghost"))
    assert exc.value.status == 404


def test_generate_unconfigured_raises_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(
        oc, "_post_async",
        lambda *a, **k: pytest.fail("must not hit the network unconfigured"),
    )
    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate("hi"))
    assert "not configured" in str(exc.value)


def test_generate_provider_error_surfaces_message_and_status(monkeypatch):
    fake = _fake_post([httpx.Response(
        400,
        json={"_tag": "InvalidRequestError",
              "message": "Model unavailable: opencode-go/x"},
    )])
    monkeypatch.setattr(oc, "_post_async", fake)
    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate("hi"))
    assert exc.value.status == 400
    assert "Model unavailable" in str(exc.value)


def test_generate_network_error_becomes_opencode_error(monkeypatch):
    monkeypatch.setattr(
        oc, "_post_async",
        _fake_post([httpx.ConnectError("refused")]),
    )
    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate("hi"))
    assert "unreachable" in str(exc.value)
    assert exc.value.status is None


def test_generate_rejects_non_string_text(monkeypatch):
    fake = _fake_post([httpx.Response(200, json={"data": {"text": 123}})])
    monkeypatch.setattr(oc, "_post_async", fake)
    with pytest.raises(oc.OpenCodeError):
        _run(oc.generate("hi"))


def test_generate_rejects_malformed_envelope(monkeypatch):
    fake = _fake_post([httpx.Response(200, json={"nope": True})])
    monkeypatch.setattr(oc, "_post_async", fake)
    with pytest.raises(oc.OpenCodeError):
        _run(oc.generate("hi"))


def test_reset_path_cache():
    oc._working_path = "/api/experimental/generate"
    oc.reset_path_cache()
    assert oc._working_path is None


# ---------------------------------------------------------------------------
# fallback chain
# ---------------------------------------------------------------------------

def test_model_candidates_defaults_to_chain():
    # Default first, configured fallback second: MiMo is attempted, GLM answers
    # when MiMo runs long.
    assert oc.model_candidates() == [
        oc.DEFAULT_MODEL_REF,
        oc.FALLBACK_MODEL_REF,
    ]


def test_model_candidates_appends_fallback_to_explicit():
    assert oc.model_candidates("opencode-go/glm-5.4") == [
        "opencode-go/glm-5.4",
        oc.FALLBACK_MODEL_REF,
    ]


def test_model_candidates_dedupes_when_explicit_is_fallback(monkeypatch):
    monkeypatch.setattr(oc, "FALLBACK_MODEL_REF", "opencode-go/mimo-v2.6-flash")
    # Requesting the fallback itself must still yield a single attempt.
    assert oc.model_candidates("opencode-go/mimo-v2.6-flash") == [
        "opencode-go/mimo-v2.6-flash"
    ]


def test_model_candidates_dedupes_default_equal_to_fallback(monkeypatch):
    monkeypatch.setattr(oc, "FALLBACK_MODEL_REF", oc.DEFAULT_MODEL_REF)
    assert oc.model_candidates() == [oc.DEFAULT_MODEL_REF]


def test_model_candidates_handles_blank_config(monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_MODEL_REF", "  ")
    monkeypatch.setattr(oc, "FALLBACK_MODEL_REF", "")
    # An explicit request still yields a usable chain.
    assert oc.model_candidates("opencode-go/glm-5.4") == ["opencode-go/glm-5.4"]


def test_generate_with_fallback_returns_first_success(monkeypatch):
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    fake = _fake_post([httpx.Response(200, json={"data": {"text": "OK"}})])
    monkeypatch.setattr(oc, "_post_async", fake)

    text, used = _run(oc.generate_with_fallback("hi"))
    assert text == "OK"
    assert used == oc.DEFAULT_MODEL_REF
    assert len(fake.calls) == 1  # first candidate succeeded


def test_generate_with_fallback_advances_on_timeout(monkeypatch):
    """A slow default must cost one attempt, then be replaced by the fallback."""
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    fake = _fake_post([
        httpx.ReadTimeout("timed out"),
        httpx.Response(200, json={"data": {"text": "FROM_GLM"}}),
    ])
    monkeypatch.setattr(oc, "_post_async", fake)

    text, used = _run(oc.generate_with_fallback("hi"))
    assert text == "FROM_GLM"
    assert used == oc.FALLBACK_MODEL_REF
    assert len(fake.calls) == 2


def test_generate_with_fallback_advances_on_provider_error(monkeypatch):
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    fake = _fake_post([
        httpx.Response(503, json={"message": "Free usage limit reached"}),
        httpx.Response(200, json={"data": {"text": "RECOVERED"}}),
    ])
    monkeypatch.setattr(oc, "_post_async", fake)

    text, used = _run(oc.generate_with_fallback("hi"))
    assert text == "RECOVERED"
    assert used == oc.FALLBACK_MODEL_REF


def test_generate_with_fallback_raises_when_all_fail(monkeypatch):
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    fake = _fake_post([
        httpx.ReadTimeout("timed out"),
        httpx.Response(503, json={"message": "quota"}),
    ])
    monkeypatch.setattr(oc, "_post_async", fake)

    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate_with_fallback("hi"))
    # The aggregate must name every candidate so the failure is diagnosable.
    assert oc.DEFAULT_MODEL_REF in str(exc.value)
    assert oc.FALLBACK_MODEL_REF in str(exc.value)
    assert "quota" in str(exc.value)
    assert len(fake.calls) == 2


def test_generate_with_fallback_unconfigured_raises_immediately(tmp_path, monkeypatch):
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(
        oc, "_post_async",
        lambda *a, **k: pytest.fail("must not hit the network unconfigured"),
    )
    with pytest.raises(oc.OpenCodeError) as exc:
        _run(oc.generate_with_fallback("hi"))
    assert "not configured" in str(exc.value)


def test_generate_with_fallback_honours_explicit_only_chain(monkeypatch):
    """The chain order must follow the caller's explicit candidate list."""
    _catalogue(monkeypatch, [
        _model("opencode-go", "first"),
        _model("opencode-go", "second"),
    ])
    fake = _fake_post([
        httpx.ReadTimeout("timed out"),
        httpx.Response(200, json={"data": {"text": "SECOND"}}),
    ])
    monkeypatch.setattr(oc, "_post_async", fake)

    text, used = _run(oc.generate_with_fallback(
        "hi", model_refs=["opencode-go/first", "opencode-go/second"]
    ))
    assert text == "SECOND"
    assert used == "opencode-go/second"


def test_generate_with_fallback_probe_timeout_bounds_only_the_first(monkeypatch):
    """A slow default must not be able to eat the whole budget.

    The first candidate is probed with the short budget; the fallback then
    still receives the full one, which is the whole point of the chain.
    """
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    seen = []

    async def fake_post(service, path, body, timeout):
        seen.append((body["model"]["id"], timeout))
        if len(seen) == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json={"data": {"text": "OK"}})

    monkeypatch.setattr(oc, "_post_async", fake_post)

    text, used = _run(oc.generate_with_fallback(
        "hi", timeout=360.0, probe_timeout=60.0
    ))
    assert text == "OK"
    assert used == oc.FALLBACK_MODEL_REF
    assert seen == [
        ("mimo-v2.6-flash", 60.0),    # probed briefly
        ("glm-5.3-flash", 360.0),     # full budget still available
    ]


def test_generate_with_fallback_without_probe_gives_all_the_budget(monkeypatch):
    _catalogue(monkeypatch, [
        _model("opencode-go", "mimo-v2.6-flash"),
        _model("opencode-go", "glm-5.3-flash"),
    ])
    seen = []

    async def fake_post(service, path, body, timeout):
        seen.append((body["model"]["id"], timeout))
        if len(seen) == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json={"data": {"text": "OK"}})

    monkeypatch.setattr(oc, "_post_async", fake_post)

    _run(oc.generate_with_fallback("hi", timeout=120.0))
    assert seen == [
        ("mimo-v2.6-flash", 120.0),
        ("glm-5.3-flash", 120.0),
    ]


# ---------------------------------------------------------------------------
# integration (skipped unless a real service is running)
# ---------------------------------------------------------------------------

def test_integration_live_service(monkeypatch):
    """End-to-end against the real local OpenCode service, if present.

    Restores the real registration file first: the autouse ``_isolate``
    fixture points the adapter at a fake one for every other test, and it
    also clears any OPENCODE_SERVICE_URL override.
    """
    monkeypatch.setattr(oc, "DEFAULT_SERVICE_FILE", _REAL_SERVICE_FILE)
    if not oc.is_available():
        pytest.skip("OpenCode service not running")

    models = oc.model_ids()
    assert models, "service up but catalogue is empty"

    default = oc.default_model()
    assert default in models
    # MiMo v2.6 is the default unless PSYCHO_OPENCODE_MODEL overrides it and
    # that override is not installed (in which case default_model falls back).
    assert default == oc.DEFAULT_MODEL_REF or oc.DEFAULT_MODEL_REF not in models

    text = _run(oc.generate("Reply with exactly: INTEGRATION_OK"))
    assert "INTEGRATION_OK" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
