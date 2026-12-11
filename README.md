# Agentic nucleus segmentation

![ci](https://github.com/abdelrahman414/agentic-segmentation/actions/workflows/ci.yml/badge.svg)

A small web app for segmenting cell nuclei in fluorescence microscopy images. An **AI agent**
looks at the image with typed tools, tries a few parameter settings and **proposes** one.
The scientist sees every tool call and trial, then decides: apply, edit or dismiss.
Nothing is applied without the user.

![screenshot](docs/screenshot.jpg)

**Stack:** Python · FastAPI · Pydantic · scikit-image · Anthropic API (Claude) · React · TypeScript · Vite · pytest · Vitest · GitHub Actions

## How it works

```
React UI ──► FastAPI ──► segmentation.py   (Otsu / local threshold / watershed)
                  │
                  └────► agent.py ──► Claude ──► tools.py (typed tools)
                                         ▲            │
                                         └── results ─┘
                         returns a structured Proposal ──► UI: Apply / Dismiss
```

- **Typed tools** (`backend/app/tools.py`): each tool is a Pydantic input model plus a function.
  The JSON schema sent to the model is generated from the same model (`strict: true`), so the
  schema and the validation cannot drift apart. Invalid input comes back to the model as an
  `is_error` tool result, so the agent can correct itself instead of crashing the request.
- **Agent loop** (`backend/app/agent.py`): a manual tool-use loop with a turn limit. Every tool
  call is logged and returned to the UI as a trace.
- **Structured output**: the final answer must match the `Proposal` schema
  (parameters, expected count, rationale, things to check by eye) and is validated again with Pydantic.
- **Human in the loop**: `/segment` only runs parameters the user sends; `/agent` only returns a
  proposal. In the UI the user can also click objects to remove false detections, then export a CSV.

## Run it

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...   (only needed for the agent)
uvicorn app.main:app --reload --port 8000

# frontend (second terminal)
cd frontend
npm install
npm run dev               # http://localhost:5173, /api is proxied to :8000
```

Or build the UI once (`npm run build`) and FastAPI serves it at http://localhost:8000.
Segmentation works without any API key; only "Propose parameters" calls the model.
The "Load sample" button generates a synthetic nucleus image, so no dataset download is needed.

## Tests

```bash
cd backend && pytest -q          # segmentation, tools, agent loop (fake client, no network), API
cd frontend && npm test          # label decoding, overlay, measurements
```

CI runs both on every push, plus a TypeScript type check and a production build.

## Limits

- Classical segmentation only. A next step is a tool that runs a learned model such as Cellpose or SAM
  and lets the agent compare it with the classical result.
- Images are kept in memory; a real deployment needs storage and sessions.
- The quality indicators have no ground truth; they flag likely problems, the user decides.
