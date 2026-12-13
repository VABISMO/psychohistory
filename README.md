<div align="center">

# 🔮 Psychohistory · Future Graph Dynamics

**A hybrid mathematical–LLM engine for grounded socio-political forecasting.**

Inspired by Asimov's *Foundation*, it projects branching futures from any scenario —
every number grounded in the live web, every probability computed by a transparent model.

[![Backend](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)](#-architecture)
[![Frontend](https://img.shields.io/badge/frontend-Next.js%2016-000000?logo=next.js&logoColor=white)](#-architecture)
[![Inference](https://img.shields.io/badge/inference-OpenCode%20%C2%B7%20Ollama-4B5563)](#-architecture)
[![Tests](https://img.shields.io/badge/tests-323-brightgreen)](#-testing)
[![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey)](#-license)

</div>

---
<img width="1682" height="895" alt="image" src="https://github.com/user-attachments/assets/4ae571ec-839a-4a85-a325-473bed5f6bb8" />

## ✨ Features

- **Branching forecast trees** — depth `D` produces `3^d` nodes per level (`3 → 12 → 39 → 120`), each spawn split into *continuation / optimistic / pessimistic*.
- **Real web grounding** — live news + Wikipedia (ES + EN) retrieval; the **top result pages are actually downloaded and read** (HTML → text), so events name **real actors** taken from the article body.
- **Broad data providers** — beyond news/Wikipedia: **Wikidata** entities, **GDELT** global news, **World Bank** + **IMF** macro figures and **PredictIt** market/election odds, plus optional **ACLED** conflict events.
- **No impossible numbers** — institutional maxima (e.g. a chamber's **350 seats**) are fetched online and injected as hard caps. *Nothing is hardcoded.*
- **Transparent mathematics** — probabilities from a normal‑CDF model with trend, radiant and depth‑decay modulation.
- **Hazard‑aware time** — Weibull hazard rates, renewal processes and Hawkes self‑exciting clustering make "the longer it is overdue, the likelier it becomes" explicit.
- **Actors modelled first‑class** — leaders, parties and institutions carry power/tenure attributes, a leader‑departure hazard and a great‑man influence weight; coalitions are solved with a Banzhaf index.
- **Coupled events** — branching uses conditioned `P(child|parent)` with dependency graphs, noisy‑OR/AND contagion and SIR‑style diffusion instead of independent gambles.
- **Uncertainty, not point estimates** — Bayesian priors, Monte Carlo propagation with 90 % credible intervals, ensembles and sensitivity analysis.
- **Evaluated, not asserted** — a backtesting harness scoring Brier score, log loss, calibration curves and lead‑time accuracy against a labelled event dataset.
- **Resilient by design** — a brace‑aware JSON *salvage* parser recovers complete events even from truncated LLM output; missing slots are back‑filled mathematically so a forecast is **always** returned.
- **Per‑event citations & numeric constraints** — every event carries its source URL, snippet and retrieval time, and every number is validated against real‑world caps fetched from the web.
- **Global summary modal** — one paragraph for the single most plausible trajectory.
- **Timeline, permalink & export** — chronological view alongside the graph, deep links (`?p=`/`?node=`), JSON export and a copy‑permalinks control.
- **Explainability panel** — per‑node branch contributions, stability index, manual probability overrides and cited evidence.
- **Two inference backends** — **OpenCode** (default) serves whatever providers your machine is already configured with, so predictions can use online models with **no credentials stored in this repo**; **Ollama** runs local models. Either can be pinned with `PSYCHO_LLM_PROVIDER`. MongoDB falls back to in‑memory `mongomock`.
- **Tested against the past** — a point‑in‑time backtest (`backtest/retrospect.py`) scores the engine on 100 resolved events from 2600 BC to today, dropping any evidence published after the forecast date so the model cannot read the answer. Contamination it cannot remove is reported rather than hidden.
- **Hardened backend** — bottleneck serialisation, sliding‑window rate limits, exponential‑backoff retries.
- **Dynamic model selector** — the UI lists the live catalogue of both backends (OpenCode providers + your local Ollama registry), best candidate first.
- **Production-ready frontend** — optimized static build, all pages prerendered, no dev tooling.

---

## 🏗 Architecture

```
┌──────────────────────────┐        ┌───────────────────────────────────────────┐
│        Frontend          │  HTTP  │                 Backend (FastAPI)         │
│  Next.js + React Flow    │ ─────► │  /predict   /models   /predictions        │
│  prompt · depth · model  │        │                                           │
│  interactive graph+modal │        │  retrieve: News · Wiki · Wikidata · GDELT │
└──────────────────────────┘        │            World Bank · IMF · PredictIt   │
                                    │            ACLED (optional)               │
                                    │                                           │
                                    │                 │                         │
                                    │                 ▼                         │
                                    │  single LLM call (OpenCode / Ollama)      │
                                    │                 │                         │
                                    │  salvage-parse → assemble tree → math     │
                                    │                 │                         │
                                    │                 ▼                         │
                                    │  MongoDB  (or in-memory mongomock)        │
                                    └───────────────────────────────────────────┘
```

**Request lifecycle:** retrieve real context → discover real‑world bounds → one constrained LLM call → resilient parse → assemble tree → attach mathematical indices → persist.

**Inference routing:** the backend picks the backend *per model*. OpenCode identifiers are namespaced `provider/model` (e.g. `opencode-go/mimo-v2.6-flash`) and route to the local OpenCode service; anything else routes to Ollama. When OpenCode answers, the configured default is tried first and a fallback model takes over if it times out or is out of quota, so a slow model degrades into a fast answer instead of a hung request. The model that actually answered is reported in `model_used`.

---

## 🧮 The Mathematics

The core is fully deterministic and documented in the in‑app whitepaper (`/paper`).

**Normal CDF operator**

```
Φ(x) = ½ · (1 + erf(x / √2))
```

**Base branch probabilities** — with magnitude `m ∈ [0,1]`, threshold `C_c = 0.5`, dispersion `σ_C = 0.15`:

```
C_t    = 0.5 + 0.3 · m
b_same = Φ( (C_t − C_c) / σ_C )
b_max  = b_same · ( 0.7 + 0.2 · (1 − 0.15 · depth) )
b_min  = max( 0.05 , b_same · ( 0.15 + 0.01 · depth ) )
```

**Trend / radiant modulation** — shifts for `rising`, `declining`, `volatile`; a *radiant* event adds `+0.25 / +0.15 / −0.10`.

**Depth decay** — distant futures are systematically less certain:

```
δ(depth) = exp( −0.3 · depth )      b_* ← clamp01( b_* · δ )
```

**Global indices**

```
λ(node) = b_same(magnitude, trend, radiant, depth = level − 1)   # stability
κ       = (1/N) · Σ λ_i                                          # coherence ∈ [0,1]
```

**Tree size**

```
N(D) = Σ_{d=1}^{D} 3^d = (3^(D+1) − 3) / 2
```

> Full derivations, parameter tables and references live at **`/paper`** in the running app.

---

## 📦 Dependencies

**Backend** — Python **3.11+** (tested on 3.13). Installed from `backend/requirements.txt`:

| Package        | Role                                  |
| -------------- | ------------------------------------- |
| `fastapi`      | HTTP API                              |
| `uvicorn`      | ASGI server                           |
| `httpx`        | async web retrieval (News/Wikipedia)  |
| `pymongo`      | MongoDB driver                        |
| `mongomock`    | in‑memory Mongo fallback              |
| `pydantic`     | data models / validation              |
| `python-dotenv`| `.env` loading                        |
| `pytest`       | test runner                           |

**Frontend** — Node.js **20+** (tested on 26). Key packages from `frontend/package.json`:

| Package                    | Role                          |
| -------------------------- | ----------------------------- |
| `next` (16) / `react` (19) | framework                     |
| `@xyflow/react`            | interactive prediction graph  |
| `tailwindcss` (v4)         | styling                       |
| `lucide-react`             | icons                         |
| `@radix-ui/*`              | accessible primitives         |

**Runtime services**

| Service  | Required | Notes                                              |
| -------- | -------- | -------------------------------------------------- |
| OpenCode | no       | **default** backend; serves the providers already configured on this machine. Read its local service file — no key lives in this repo. |
| Ollama   | no       | local LLM inference; pull at least one model. Used when OpenCode is off or as `PSYCHO_LLM_PROVIDER=ollama`. |
| MongoDB  | no       | optional; falls back to in‑memory `mongomock`      |

At least one backend must be up. If neither responds, the engine still returns a
forecast from the deterministic mathematical model.

---

## 🚀 Quickstart

### 0. Clone

```bash
git clone https://github.com/VABISMO/psychohistory.git
cd psychohistory
```

### 1. Install an inference backend

**Option A — OpenCode (default).** With [OpenCode](https://opencode.ai) installed
and signed in, its background service is discovered automatically from
`~/.local/state/opencode/service.json`. Nothing else to configure:

```bash
opencode serve        # if the service is not already running
```

**Option B — Ollama.** Install [Ollama](https://ollama.com), make sure the daemon
is running, then pull a model:

```bash
ollama pull llama3
```

Set `PSYCHO_LLM_PROVIDER=ollama` in `backend/.env` to skip OpenCode entirely.

### 2. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # adjust if needed
uvicorn psychohistory.main:app --host 0.0.0.0 --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev -- --port 3000
```

### 4. One‑shot launchers

```bash
./start.sh          # development (hot reload)
./start-prod.sh     # production (optimized build, no dev tooling)
```

Both start backend + frontend in the background and log to `.logs/`.

| Service    | URL                          |
| ---------- | ---------------------------- |
| Frontend   | http://localhost:3000        |
| Whitepaper | http://localhost:3000/paper  |
| Backend    | http://localhost:8000        |
| API docs   | http://localhost:8000/docs   |

---

## 🖥️ Usage

1. Open **http://localhost:3000**.
2. **Write a scenario** in the prompt bar — or click one of the example chips
   (US midterms, Russia/Ukraine, China 21st Party Congress, Iran, Israel, Europe, Spain 29‑Nov‑2026).
3. Choose the **Depth** (1–5) — how many generations of future events to project.
4. Pick a **model** from the dropdown (populated from both backends — OpenCode's live catalogue first, then your local Ollama registry).
5. Press **Generate prediction** (or `Cmd/Ctrl + Enter`). CPU inference takes a few minutes.
6. **Explore the graph** — pan/zoom; click any node for its details: probability,
   magnitude, trend, estimated **date** and **duration**.
7. Click **Summary** to open the modal with the single most plausible future.
8. The whitepaper (**`/paper`**) is linked discreetly in the header ("whitepaper").

---

## 💻 Console client

`psychohistory-cli` runs the same engine from a terminal. It installs from PyPI
with **no dependencies** — it speaks HTTP through the standard library:

```bash
pip install psychohistory-cli
```

It talks to a running backend (see [Quickstart](#-quickstart)):

```console
$ psychohistory health
  status    online
  ready     yes
  ● opencode
  ○ ollama

$ psychohistory predict "Spain snap general election 29 November 2026" --depth 3
$ psychohistory models
$ psychohistory predictions --limit 5
$ psychohistory show 97dda917-301a-4970-ab00-f1dca71f5568
```

| Command        | What it does                                  |
| -------------- | --------------------------------------------- |
| `predict`      | generate a branching forecast tree            |
| `models`       | every model, grouped by provider              |
| `health`       | backend status and which inference backends answer |
| `predictions`  | recent predictions, newest first              |
| `show <id>`    | one prediction in full                        |

`--json` prints the raw payload and nothing else, so it is safe to pipe. Set
`PSYCHO_HOST` (default `http://localhost:8000`) or pass `--host` to reach another
backend. Exit codes: `0` success, `1` failure, `130` interrupt. Full reference in
[`cli/README.md`](cli/README.md).

---

## 🏭 Production

Build once, serve optimized:

```bash
./start-prod.sh
```

Or manually:

```bash
# frontend
cd frontend
npm run build
npm start -- --port 3000      # or: ./node_modules/.bin/next start --port 3000

# backend
cd backend
venv/bin/uvicorn psychohistory.main:app --host 0.0.0.0 --port 8000
```

`npm run build` prerenders both routes as static (`○ /`, `○ /paper`) and runs
TypeScript checks. In production there is **no developer overlay or dev‑tools
indicator** at all.

For a hardened backend deployment, put the FastAPI app behind a process manager
and a reverse proxy, and set `MONGO_URI` to a real MongoDB instance.

---

## 🔌 API

| Method | Endpoint            | Description                                            |
| ------ | ------------------- | ------------------------------------------------------ |
| `POST` | `/predict`          | Generate a forecast tree. Body: `prompt`, `depth`, `model?`, `as_of?` (point-in-time cutoff) |
| `GET`  | `/models`           | Models from every backend, best‑first + `default`, plus OpenCode service status |
| `GET`  | `/health`           | Liveness: process status, `ready`, and which backends answer |
| `GET`  | `/v1/models`        | OpenAI-shaped model listing, for clients that discover by convention (discovery only) |
| `POST` | `/v1/chat/completions` | Explicit `501` — this server forecasts scenarios, it does not serve chat |
| `GET`  | `/predictions`      | Recent persisted predictions (summaries), newest first |
| `GET`  | `/predictions/{id}` | Fetch one full prediction by id (permalink deep link)  |
| `GET`  | `/`                 | Health check                                           |

**Example**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Spain snap general election 29 November 2026", "depth": 2}'
```

---

## ⚙️ Configuration

Configuration is read from `backend/.env`:

| Variable      | Default                     | Description                                   |
| ------------- | --------------------------- | --------------------------------------------- |
| `MONGO_URI`   | `mongodb://mongo:27017/`    | Mongo connection; falls back to `mongomock`   |
| `PSYCHO_LLM_PROVIDER` | `opencode`         | `opencode` (default), `ollama`, or `auto`     |
| `OLLAMA_HOST` | `http://localhost:11434`    | Ollama endpoint                               |

**OpenCode** needs no secret in this repo: the adapter reads the registration
file the OpenCode service writes itself (`~/.local/state/opencode/service.json`,
mode `0600`, outside the repository) and forwards it as HTTP Basic on loopback.
For a remote instance, override with environment instead:

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `OPENCODE_SERVICE_URL` | *(from service file)* | Base URL of an OpenCode service |
| `OPENCODE_SERVICE_PASSWORD` | *(from service file)* | Service password for that URL |
| `OPENCODE_SERVICE_FILE` | `~/.local/state/opencode/service.json` | Alternate registration file |
| `PSYCHO_OPENCODE_MODEL` | `opencode-go/mimo-v2.6-flash` | Model tried first, as `provider/model` |
| `PSYCHO_OPENCODE_FALLBACK_MODEL` | `opencode-go/glm-5.3-flash` | Answers when the first model times out |
| `PSYCHO_OPENCODE_TIMEOUT` | `60` | Seconds allowed per model attempt |

Optional data providers (all keyless by default): set `ACLED_API_KEY` + `ACLED_EMAIL` to enable ACLED conflict events; set `PSYCHO_DATASOURCES=0` to disable the extra providers (Wikidata, GDELT, World Bank, IMF, PredictIt).

Tuning knobs are environment variables (documented with their defaults in
`backend/.env.example`): `PSYCHO_SEMANTIC_MAX_DEPTH`, `PSYCHO_ACTOR_SHIFT`,
`PSYCHO_UNCERTAINTY_STRENGTH`, `PSYCHO_QUERY_MODEL`, `PSYCHO_OLLAMA_MODEL`,
plus `PREFERRED_MODELS` and the sampling/token caps in
`psychohistory/services/ollama_provider.py`. Unset or malformed values fall
back to the documented default, so a typo cannot stop the app from starting.

---

## 🧪 Testing

Backend (**323 tests** — probability math, hazard/renewal, actors, coupling, uncertainty, grounding, evaluation, JSON salvage/grouping, tree assembly, data sources, OpenCode/Ollama backends, API routes):

Each file is a dependency‑free runner that works on its own, exactly as CI
invokes it. Two of them (`test_opencode.py`, `test_api.py`) need `pytest`,
which is already in `requirements.txt`:

```bash
cd backend
for f in tests/test_*.py; do venv/bin/python "$f"; done
```

`pytest tests/ -v` also works if you have pytest installed.

Frontend type‑check and lint:

```bash
cd frontend
npx tsc --noEmit
npm run lint
```

Both run automatically on every pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## 🕰 Retrospective evaluation

The engine can be scored against events that already happened, using
`backtest/retrospect.py` and the proper scoring rules in `evaluation/metrics.py`:

```bash
cd backend
venv/bin/python -m backtest.retrospect --dataset contemporary --limit 50
venv/bin/python -m backtest.retrospect --dataset ancient --limit 50
venv/bin/python -m backtest.retrospect --only spain_2019 brexit_2020
venv/bin/python -m backtest.retrospect --dataset all --json results.json
```

| set | records | what it covers |
| --- | --- | --- |
| `modern` / `contemporary` | 50 | recent socio-political questions (`evaluation/dataset.py`) |
| `historical` | 28 | Salamis → fall of the USSR (`evaluation/historical.py`) |
| `ancient` | 50 | 2600 BC – 53 BC, deep antiquity |
| `all` | 128 | every set concatenated |

**Contamination controls.** `POST /predict` and the harness accept an `as_of`
cutoff; retrieval then drops evidence published after it and drops anything
undated, macro figures are excluded, and the prompt states the forecast date
and forbids later outcomes. The model's own parametric knowledge *cannot* be
filtered without a time-sliced model, so these scores are an **upper bound on
skill**, not an unbiased measurement — the harness says so in its own output.

**Current results** (50 contemporary + 50 ancient, zero failures):

| set | brier | skill vs base rate | AUC | ECE | mean \|p−y\| |
| --- | --- | --- | --- | --- | --- |
| contemporary | 0.1217 | **+0.484** | 0.934 | 0.140 | 0.247 |
| ancient | 0.2179 | **+0.054** | 0.808 | 0.235 | 0.386 |

Positive skill means it beats always answering the base rate. It still does
not peek: it assigns 0.07 to a 2020 COVID vaccine and 0.30 to an impeachment
it knows happened.

**How much of the error is fixable?** `evaluation/calibration.py` fits a
two-parameter Platt correction to these very pairs and the harness reports
what it would recover — reported, *not* applied, because production branch
probabilities have no ground truth to fit against:

| set | mean p (base rate) | Brier | ECE |
| --- | --- | --- | --- |
| contemporary raw → fitted | 0.514 → 0.621 (0.62) | 0.122 → 0.105 | 0.109 → 0.055 |
| ancient raw → fitted | 0.421 → 0.633 (0.64) | 0.218 → 0.161 | 0.229 → 0.108 |

So a little over half the ancient-set error is a fixable calibration shift
rather than a ranking failure — which is exactly the gap section 11 of the
whitepaper names as the next thing to close.

**How often is it close?** (100 events, \|p−y\| = distance from the answer)

| \|p−y\| | ≤0.10 | 0.10–0.25 | 0.25–0.50 | 0.50–0.70 | ≥0.70 |
| --- | --- | --- | --- | --- | --- |
| share | **27 %** | 19 % | 31 % | 9 % | 14 % |
| | ← **46 % within 0.25** → | | | | |

**Predicts well** (≤ 0.10 — 27 events in total, 10 shown) — and it is
balanced: of those 27, **13 are things that happened and 14 that did not**, so
the good scores are not just it agreeing with everything.

| event | set | p | y | what it got right |
| --- | --- | --- | --- | --- |
| `france_2022` | contemporary | 0.99 | 1 | French presidential election goes ahead |
| `us_2020` | contemporary | 0.99 | 1 | US presidential election goes ahead |
| `germany_2021` | contemporary | 0.99 | 1 | German federal election goes ahead |
| `trump_convict_2020` | contemporary | 0.01 | 0 | Senate does **not** convict |
| `catalonia_2018` | contemporary | 0.01 | 0 | independence is **not** recognised |
| `tokyo_cancelled_2021` | contemporary | 0.02 | 0 | Olympics are **not** abandoned |
| `tpp_ratify_2020` | contemporary | 0.02 | 0 | TPP is **not** ratified |
| `egypt_conquers_meso` | ancient | 0.02 | 0 | Egypt does **not** take Mesopotamia |
| `sicilian_expedition_415` | ancient | 0.02 | 0 | Athens does **not** take Sicily |
| `rome_rules_by_emperor_100` | ancient | 0.03 | 0 | no emperor before 100 BC |

**Predicts badly** (≥ 0.70, 14 events) — **13 of the 14 are things that
happened**. The single miss the other way is a wording problem in the dataset
(`alexander_reaches_india_326` asks about *conquering* India; he reached it
and stopped).

| event | set | p | y | what it missed |
| --- | --- | --- | --- | --- |
| `akrotiri_1500` | ancient | 0.05 | 1 | eruption buries the town |
| `covid_vaccine_2020` | contemporary | 0.07 | 1 | vaccine authorised within the year |
| `han_founded_202` | ancient | 0.10 | 1 | Han dynasty founded |
| `maurya_founded_305` | ancient | 0.12 | 1 | Maurya empire founded |
| `cyrus_founds_empire_550` | ancient | 0.15 | 1 | Achaemenid empire founded |
| `alexander_reaches_india_326` | ancient | 0.85 | 0 | *(dataset wording, see above)* |
| `pyramids_2500` | ancient | 0.20 | 1 | pyramid completed |
| `abraham_2020` | contemporary | 0.25 | 1 | Abraham Accords signed |
| `gaza_war_2023` | contemporary | 0.25 | 1 | war breaks out in October |
| `brazil_2018` | contemporary | 0.25 | 1 | Bolsonaro elected |
| `leuctra_371` | ancient | 0.25 | 1 | Thebes beats Sparta |
| `trump_impeach_2019` | contemporary | 0.30 | 1 | House impeaches in December |
| `marathon_490` | ancient | 0.30 | 1 | Greeks win at Marathon |
| `ashoka_buddhism_240` | ancient | 0.30 | 1 | Ashoka converts |

The pattern in that second table is the whole remaining calibration problem:
it is good at **denying** things and at **scheduled** things, and too cautious
about **contingent** things that then happen.

---

## 🛠 Troubleshooting

| Symptom | Fix |
| ------- | --- |
| Model dropdown says **"no local models"** | Start one backend: `opencode serve`, or `ollama serve` + `ollama pull llama3`. Check `GET /models` — it reports `opencode_available` and `ollama_available`. |
| **OpenCode models missing** | `curl http://localhost:8000/models` shows `opencode.available: false` — the service is down or its registration file moved. Run `opencode service status`. |
| **A prediction falls back mid-run** | Expected: the default model timed out or is out of quota and the fallback answered. The log prints `OpenCode fell back: <a> -> <b>` and `model_used` reports the model that actually replied. |
| **Predictions are very slow** | CPU inference (~6–7 tok/s) on Ollama, or a slow reasoning model on OpenCode. Lower the depth, pick a `*-flash` model, or reduce `PSYCHO_OPENCODE_TIMEOUT`. |
| MongoDB not installed | Nothing to do — the backend auto‑falls back to in‑memory `mongomock`. |
| `Address already in use` | Another process holds port 3000/8000; kill it or change the port. |
| Stale/odd frontend behaviour in dev | Delete `frontend/.next` and restart. |
| Dev overlay / issue badge appearing | It is Next's error indicator — it only shows on a real error. Production builds never show it. |

---

## 📁 Project Structure

```
psychohistory/
├── backend/
│   ├── psychohistory/
│   │   ├── main.py              # FastAPI app, routes, rate-limit middleware
│   │   ├── models.py            # Pydantic models (Actor, Citation, Event, PredictionNode, PredictionResult, TemporalInfo)
│   │   ├── config_db.py         # Mongo with mongomock + file-store fallback
│   │   └── services/
│   │       ├── predictor.py     # engine: prompt, salvage parser, math fallback
│   │       ├── llm.py           # inference backends behind one interface (routing, model choice)
│   │       ├── opencode_provider.py # online models via the local OpenCode service
│   │       ├── ollama_provider.py   # local daemon: tags, RAM policy, schema decoding
│   │       ├── templates.py     # headline/description templates for non-LLM nodes
│   │       ├── mathutil.py      # clamp helpers shared by the math modules
│   │       ├── search.py        # News + Wikipedia, constraint discovery, as_of filter
│   │       ├── web.py           # Bing search + page fetching/HTML→text, RSS dates
│   │       ├── datasources.py   # Wikidata, GDELT, World Bank, IMF, PredictIt, ACLED
│   │       ├── temporal.py      # time axis, Weibull hazard, renewal, Hawkes
│   │       ├── actors.py        # actors, leader-departure hazard, coalitions
│   │       ├── coupling.py      # conditioned branching, noisy-OR/AND, diffusion
│   │       ├── uncertainty.py   # Bayesian priors, Monte Carlo, ensembles, HMM
│   │       ├── grounding.py     # citations, source provenance, date resolution
│   │       ├── constraints.py   # numeric constraint store + validation
│   │       ├── schema.py        # JSON-schema output contract + field limits
│   │       ├── calibration.py   # Platt scaling for forecast calibration
│   │       └── limiter.py       # Bottleneck, RateLimiter, retries
│   ├── evaluation/              # labelled datasets (modern/historical/ancient), metrics, scoreboard
│   ├── scripts/                # maintenance (probability backfill)
│   ├── backtest/
│   │   ├── retrospect.py        # point-in-time backtest against resolved events
│   │   └── temporal_backtest.py # hazard/renewal backtest on recurring dates
│   ├── tests/                   # 323 tests across 18 stdlib suites
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── src/
│       ├── app/page.tsx             # main UI
│       ├── app/paper/page.tsx       # whitepaper
│       ├── components/prediction-graph.tsx
│       └── lib/api.ts
├── cli/                       # PyPI package: psychohistory-cli
│   ├── src/psychohistory_cli/
│   │   ├── cli.py             # subcommands, argparse, HTTP via urllib
│   │   └── banner.py          # figlet art, width-adaptive
│   ├── tests/                 # 23 offline tests (HTTP stubbed)
│   ├── pyproject.toml
│   └── README.md
├── scripts/
│   └── release.py             # bump the version everywhere, then tag
├── .github/workflows/
│   ├── ci.yml                 # backend + CLI tests, package build, frontend
│   └── publish.yml            # build and publish to PyPI on a v* tag
├── start.sh                     # development launcher
├── start-prod.sh                # production launcher (build + serve)
├── CHANGELOG.md
├── ROADMAP.md                   # future development checklist
└── README.md
```

---

## 📜 License

Released under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)** — free to share and adapt for non‑commercial purposes, with attribution. Commercial use is not permitted. See [`LICENSE`](LICENSE).

<div align="center"><sub>Generated locally · deterministically documented.</sub></div>
