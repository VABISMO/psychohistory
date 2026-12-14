# psychohistory-cli

Console client for **Psychohistory · Future Graph Dynamics** — a hybrid
mathematical–LLM engine for grounded socio-political forecasting.

```
 ____  ______   ______ _   _  ___  _   _ ___ ____ _____ ___  ______   __
|  _ \/ ___\ \ / / ___| | | |/ _ \| | | |_ _/ ___|_   _/ _ \|  _ \ \ / /
| |_) \___ \\ V / |   | |_| | | | | |_| || |\___ \ | || | | | |_) \ V /
|  __/ ___) || || |___|  _  | |_| |  _  || | ___) || || |_| |  _ < | |
|_|   |____/ |_| \____|_| |_|\___/|_| |_|___|____/ |_| \___/|_| \_\|_|_
```

The client talks to a **running backend** over HTTP. It is not the engine: the
retrieval, the LLM calls and the mathematics all live in the service.

## Install

```bash
pip install psychohistory-cli
```

No dependencies — it speaks HTTP through the standard library, so installing it
pulls nothing but Python.

## Start a backend

```bash
git clone https://github.com/VABISMO/psychohistory.git
cd psychohistory && ./start.sh          # backend on :8000, UI on :3001
```

## Use

```console
$ psychohistory health
  status    online
  ready     yes
  ● opencode
  ○ ollama

$ psychohistory models
  default: opencode-go/mimo-v2.6-flash

  opencode-go  (31)
    → mimo-v2.6-flash
      glm-5.4
      …

$ psychohistory predict "Spain snap general election 29 November 2026" --depth 3
$ psychohistory predict "Algiers and the Sahel" --as-of 2019-01-01 --json
$ psychohistory predictions --limit 5
$ psychohistory show 97dda917-301a-4970-ab00-f1dca71f5568
```

### Commands

| command | what it does |
| --- | --- |
| `predict` | generate a branching forecast tree |
| `models` | list every model, grouped by provider |
| `health` | backend status and which inference backends answer |
| `predictions` | recent predictions, newest first |
| `show <id>` | one prediction in full |

### `predict` options

| option | default | meaning |
| --- | --- | --- |
| `--depth 1-5` | `2` | tree depth; `3¹+…+3^depth` nodes |
| `--model ID` | backend's choice | model identifier from `psychohistory models` |
| `--as-of DATE` | — | point-in-time cutoff: only evidence published on or before it is used, so a retrospective forecast cannot read the answer |
| `--json` | off | print the payload and nothing else (safe to pipe) |
| `--timeout N` | `900` | seconds to wait; a depth-4 tree authors 120 events |

## Configuration

| variable | default | purpose |
| --- | --- | --- |
| `PSYCHO_HOST` | `http://localhost:8000` | backend base URL |
| `PSYCHO_TIMEOUT` | `900` | predict timeout |
| `NO_COLOR` | — | disable coloured output |

Or pass `--host URL` to override per call.

## Exit codes

| code | meaning |
| --- | --- |
| `0` | success |
| `1` | the backend refused, is unreachable, or has no models |
| `130` | interrupted |

## Development

```bash
cd cli
python -m pytest tests -q
python -m build          # writes dist/
```

## License

Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0) — see
[LICENSE](LICENSE). Commercial use is not permitted.
