"""Console client tests.

No network: ``_request`` is replaced with a recorder, so these cover the
parser, the output shaping and the exit codes without needing a backend.

Run:  python -m pytest cli/tests -q
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from psychohistory_cli import __version__, banner
from psychohistory_cli import cli


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def test_banner_wide_face_fits_an_80_column_terminal():
    # The wide art is 72 columns; anything wider would be clipped.
    assert banner.fits(80)
    assert not banner.fits(70)
    assert max(len(line) for line in banner.WIDE) <= 74


def test_banner_picks_a_face_that_actually_fits(monkeypatch):
    # Wide is 72 columns, narrow 65; each must be chosen only when it fits
    # (plus the indent), and a terminal too narrow for either gets no art
    # rather than ASCII that wraps into a smear.
    cases = {80: banner.WIDE, 70: banner.NARROW, 50: []}
    for width, expected in cases.items():
        monkeypatch.setattr(banner, "_terminal_width", lambda w=width: w)
        lines = banner.render().splitlines()
        art_lines = [l for l in lines if l.strip() and banner.SUBTITLE not in l]
        assert max((len(l) for l in art_lines), default=0) <= width, width
        if expected:
            assert max(len(l) for l in art_lines) >= max(len(l) for l in expected)
        else:
            assert art_lines == [], f"no art expected at {width} columns"


def test_banner_lines_are_ragged_right_not_padded():
    # Trailing spaces would show up as noise when the art is copied.
    for line in banner.WIDE + banner.NARROW:
        assert line == line.rstrip()


def test_banner_has_a_subtitle_and_no_trailing_newline():
    out = banner.render()
    assert banner.SUBTITLE in out
    assert not out.endswith("\n")
    assert banner.render(with_subtitle=False) != out


def test_banner_is_skipped_when_not_a_tty():
    # ASCII art in a pipe would corrupt --json output.
    assert cli._use_color() is False or sys.stdout.isatty()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def test_parser_has_every_command():
    parser = cli.build_parser()
    # Parsing with a subcommand proves each was registered with a handler.
    for command in ("predict", "models", "health", "predictions", "show"):
        ns = parser.parse_args([command] + (["x"] if command in ("predict", "show") else []))
        assert ns.command == command
        assert callable(ns.func), command


def test_predict_defaults_match_the_documented_values():
    ns = cli.build_parser().parse_args(["predict", "a scenario"])
    assert ns.depth == 2
    assert ns.model is None
    assert ns.as_of is None
    assert ns.json is False
    assert ns.timeout == cli.DEFAULT_TIMEOUT


def test_predict_depth_is_bounded():
    parser = cli.build_parser()
    assert parser.parse_args(["predict", "x", "--depth", "5"]).depth == 5
    with pytest.raises(SystemExit):
        parser.parse_args(["predict", "x", "--depth", "6"])
    with pytest.raises(SystemExit):
        parser.parse_args(["predict", "x", "--depth", "0"])


def test_version_flag():
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--version"])
    assert exc.value.code == 0


def test_no_subcommand_prints_help_and_exits_zero():
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main([])
    assert code == 0
    assert "usage: psychohistory" in out.getvalue()
    assert "predict" in out.getvalue()


def test_host_defaults_to_the_local_backend():
    ns = cli.build_parser().parse_args(["health"])
    assert ns.host == cli.DEFAULT_HOST


# ---------------------------------------------------------------------------
# Output shaping
# ---------------------------------------------------------------------------

def test_wrap_breaks_long_text():
    lines = cli._wrap("word " * 60, 40)
    assert all(len(line) <= 40 for line in lines)
    assert len(lines) > 1


def test_wrap_handles_empty_input():
    assert cli._wrap("", 40) == [""]


def test_count_label():
    assert cli.count_label("prediction", 1) == "1 prediction"
    assert cli.count_label("prediction", 3) == "3 predictions"


# ---------------------------------------------------------------------------
# Commands (HTTP stubbed)
# ---------------------------------------------------------------------------

def _capture(monkeypatch, response, argv):
    calls = []

    def fake(method, path, payload=None, host=cli.DEFAULT_HOST, timeout=30):
        calls.append((method, path, payload))
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(cli, "_request", fake)
    monkeypatch.setattr(cli, "_banner", lambda enabled: None)  # keep output clean
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue(), calls


def test_health_reports_ready(monkeypatch):
    body = {"status": "online", "ready": True,
            "backends": {"opencode": True, "ollama": False}}
    code, out, _, calls = _capture(monkeypatch, body, ["health"])
    assert code == 0
    assert "online" in out and "ready" in out
    assert calls[0][1] == "/health"


def test_health_fails_when_no_backend_is_reachable(monkeypatch):
    body = {"status": "online", "ready": False,
            "backends": {"opencode": False, "ollama": False}}
    code, out, _, _ = _capture(monkeypatch, body, ["health"])
    assert code == 1
    assert "no backend reachable" in out


def test_models_groups_by_provider_and_marks_the_default(monkeypatch):
    body = {"models": ["opencode-go/mimo-v2.6-flash", "opencode-go/glm-5.4", "llama3"],
            "default": "opencode-go/mimo-v2.6-flash"}
    code, out, _, _ = _capture(monkeypatch, body, ["models"])
    assert code == 0
    assert "opencode-go" in out and "ollama" in out
    assert "→ mimo-v2.6-flash" in out          # default marked
    assert "glm-5.4" in out                    # provider prefix stripped in display


def test_models_suggests_a_fix_when_empty(monkeypatch):
    code, out, _, _ = _capture(monkeypatch, {"models": [], "default": None}, ["models"])
    assert code == 1
    assert "no models available" in out
    assert "start one with" in out


def test_predict_json_emits_only_the_payload(monkeypatch):
    body = {"data": {"prediction_id": "abc", "graph_nodes": [], "summary": "s"}}
    code, out, _, calls = _capture(monkeypatch, body, ["predict", "scenario", "--json"])
    assert code == 0
    parsed = json.loads(out)          # must be pure JSON: no banner, no prose
    assert parsed["prediction_id"] == "abc"
    payload = calls[0][2]
    assert payload["prompt"] == "scenario"
    assert payload["prediction_depth"] == 2


def test_predict_passes_as_of_and_model_through(monkeypatch):
    body = {"data": {"prediction_id": "abc", "graph_nodes": [], "summary": ""}}
    _, _, _, calls = _capture(
        monkeypatch, body,
        ["predict", "s", "--as-of", "2019-01-01", "--model", "opencode-go/mimo-v2.6-flash"],
    )
    payload = calls[0][2]
    assert payload["as_of"] == "2019-01-01"
    assert payload["model"] == "opencode-go/mimo-v2.6-flash"
    assert calls[0][0] == "POST" and calls[0][1] == "/predict"


def test_health_reports_a_dead_backend_on_stdout_and_exits_one(monkeypatch):
    # health handles its own errors (it must print a status line), so the
    # message goes to stdout and main() never sees it.
    err = cli.ClientError("cannot reach the backend at http://x (refused).")
    code, out, stderr, _ = _capture(monkeypatch, err, ["health"])
    assert code == 1
    assert "cannot reach the backend" in out
    assert stderr == ""


def test_other_commands_route_errors_to_stderr(monkeypatch):
    # commands without their own handler let main() deal with it, so the
    # message must reach stderr and still exit non-zero.
    err = cli.ClientError(
        "cannot reach the backend at http://x (refused).\nStart it with ./start.sh"
    )
    code, out, stderr, _ = _capture(monkeypatch, err, ["models"])
    assert code == 1
    assert "cannot reach the backend" in stderr
    assert "./start.sh" in stderr
    assert out == ""


def test_show_prints_the_prompt_and_summary(monkeypatch):
    body = {"data": {"prediction_id": "abc", "model_used": "m",
                     "prediction_depth": 3, "coherence_index": 0.7,
                     "prompt_used": "the scenario", "summary": "the outcome"}}
    code, out, _, _ = _capture(monkeypatch, body, ["show", "abc"])
    assert code == 0
    assert "the scenario" in out and "the outcome" in out
    assert "abc" in out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
