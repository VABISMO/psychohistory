# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-13

### Added

**Console client**

- **`psychohistory-cli`**, published to PyPI: `predict`, `models`, `health`,
  `predictions` and `show`, with a figlet-style banner and an adaptive width so
  the art never wraps. **Zero dependencies** — it speaks HTTP through `urllib`,
  so `pip install psychohistory-cli` pulls nothing but Python.
- **`--json`** prints the payload and nothing else, so a forecast can be piped
  into `jq` without the prose around it.
- `--as-of` for point-in-time forecasts: only evidence published on or before
  the date is used, so a retrospective run cannot read the answer.

**Release automation**

- **`.github/workflows/publish.yml`**: builds the distribution, runs
  `twine check`, verifies the `v*` tag matches `cli/pyproject.toml` and
  publishes with `pypa/gh-action-pypi-publish`. The API token lives in a
  repository secret and is never written to this repository.
- **`scripts/release.py`** bumps the version in all six places it is recorded
  (backend, frontend, both CLI files, the lock file and this changelog) in one
  command, and can run the suites, commit and tag behind `--test --commit --tag`.
- The backend's version-consistency test now also asserts the CLI's two version
  sources agree, so a drifted release fails CI rather than shipping.

### Fixed

- The banner overflowed terminals narrower than the art; it now picks the widest
  face that fits and drops the art entirely below ~67 columns rather than
  wrapping it into a smear.
- `--json` on `predict` emitted banner and status prose before the payload,
  which broke `json.loads` on the output.

## [1.0.0] - 2026-12-13

First tagged release. The engine, its two inference backends, its evaluation
harness and its documentation are all in a state worth pinning.

### Added

**Inference**

- **OpenCode backend** (default): routes to whatever model providers the local
  machine is already configured with, so predictions can use online models with
  **no credential stored in this repository**. The adapter reads the service
  file OpenCode writes itself and forwards it as HTTP Basic on loopback.
- **`services/llm.py`** puts every backend behind one interface: registration
  order, routing and model choice live in one place, so the API default, the UI
  dropdown and the search layer cannot drift apart. Adding a third backend no
  longer means editing the predictor or `search.py`.
- **`services/ollama_provider.py`**: tag discovery, the single-resident-model
  RAM policy, and the only backend that accepts a JSON schema in `format`.
- A **model chain**: the configured default is probed briefly and a fallback
  answers if it times out or runs out of quota, so a slow model degrades into a
  fast answer rather than a hung request. `model_used` reports whichever model
  actually replied.
- `POST /v1/models`-style discovery at **`GET /v1/models`** (OpenAI shape), an
  explicit **501** from `/v1/chat/completions`, and **`GET /health`** reporting
  which backends are reachable.

**Evaluation**

- **`backtest/retrospect.py`**: scores resolved questions with the existing
  proper scoring rules (Brier, log loss, calibration, AUC).
- **Point-in-time retrieval**: `as_of` drops evidence published after the
  cutoff, drops anything undated, and excludes macro figures — so a
  retrospective run cannot read the answer off the news. The prompt states the
  forecast date and forbids later outcomes.
- **Three labelled datasets** — 50 contemporary, 28 historical, 50 ancient
  (2600 BC – 53 BC) — 128 records in total, ordered with `year_of()` because
  `"45 BC"` sorts after `"44 BC"` while happening before it.
- **`evaluation/calibration.py`**: fits a two-parameter Platt correction to
  forecast/outcome pairs and reports what it would recover. Reported, not
  applied — production branch probabilities have no ground truth to fit against.

**Frontend**

- Waiting is no longer invisible: an elapsed clock against a per-depth estimate
  derived from measured runs, plus the event count.
- The model selector groups 40+ identifiers by provider instead of one flat
  list where `opencode-go/mimo…` and `opencode/mimo…` were indistinguishable.
- A Psychohistory favicon replaces the stock Next.js icon; the generator lives
  in `frontend/scripts/make-favicon.py`.

### Fixed

- **A false privacy claim.** The whitepaper stated "No data ever leaves the
  machine", which stopped being true when OpenCode became the default backend.
- **Branch probabilities were invented by the UI.** `_compute_probability()`
  returns three values and only the first was stored, so the frontend
  re-derived the other two with constants that disagreed with the model:
  measured across 2640 nodes, 43 % of optimistic and 52 % of pessimistic
  readings differed by more than ten points, worst case `max 100% / min 36%`
  displayed against a computed `88% / 74%`. All three are stored now, the
  post-hoc adjustments move them together, and saved predictions were backfilled.
- **Generic prompts produced "the incumbent" everywhere.** The fallback built
  its actor pool from the prompt alone, so a lower-case scenario matched no
  capitalised run and every templated node used the neutral actor. The pool is
  now harvested from the retrieved evidence.
- **Citations were silently dropped** the moment `published_at` was added,
  because `normalize_citation(**record)` raised `TypeError`. The field is real
  now and unknown keys are skipped instead.
- `/predictions` had no sort, so "recent" quietly stopped meaning recent.
- The fallback budget was five seconds tighter than a full tree needs, so runs
  dropped to the three-node mathematical model.
- Four dead imports (AST scan), stale test counts in the README, and
  `test_opencode.py` missing the `sys.path` block every other test module
  carries — it only worked under pytest, so CI would have failed.

### Changed

- `SEMANTIC_MAX_DEPTH` (default 4), actor shift and uncertainty strength are
  environment variables documented in `.env.example`, with malformed values
  falling back to the default.
- Field length caps and the clamp helpers are shared constants instead of
  literals repeated across modules; year bounds live in one place and roll over
  with the calendar.
- Templates moved to `services/templates.py`; `predictor.py` shrank from 1618
  to 1376 lines.

### Security

- No credential is stored in the repository. A scan across every tracked file
  finds no key material; the OpenCode adapter reads a mode-0600 file outside
  the repo and never logs its contents.
- CI runs on `push` to `main` as well as on pull requests, so the merge result
  itself is verified rather than only the branch.

### Testing

- 323 tests across 18 modules, each runnable standalone exactly as CI invokes
  them. The workflow's shell was verified against a deliberately failing test
  rather than assumed.

[1.0.0]: https://github.com/VABISMO/psychohistory/releases/tag/v1.0.0
