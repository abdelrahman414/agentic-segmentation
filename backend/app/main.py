"""FastAPI backend.

The user is always in charge: /segment runs only the parameters the user sends,
/agent only *returns* a proposal, which the UI shows next to an Apply button.
"""
from __future__ import annotations

import base64
import io
import uuid
from pathlib import Path

import anthropic
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import segmentation as seg
from .agent import AgentError, propose
from .tools import Session

MAX_SIDE = 1024
IMAGES: dict[str, np.ndarray] = {}   # in-memory store; a real deployment would use object storage

app = FastAPI(title="Agentic nucleus segmentation")


def get_client():
    """Anthropic client. Overridden in tests. Credentials: `ant auth login` or ANTHROPIC_API_KEY."""
    try:
        return anthropic.Anthropic()
    except anthropic.AnthropicError as e:
        raise HTTPException(503, f"No Anthropic credentials: {e}")


def _store(img: np.ndarray) -> dict:
    image_id = uuid.uuid4().hex[:12]
    IMAGES[image_id] = img
    return {"id": image_id, "height": int(img.shape[0]), "width": int(img.shape[1])}


def _get(image_id: str) -> np.ndarray:
    if image_id not in IMAGES:
        raise HTTPException(404, "image not found")
    return IMAGES[image_id]


@app.post("/api/images/sample")
def create_sample(seed: int = 0) -> dict:
    return _store(seg.synthetic_nuclei(seed=seed))


@app.post("/api/images")
async def upload(file: UploadFile) -> dict:
    try:
        im = Image.open(io.BytesIO(await file.read())).convert("L")
    except Exception:
        raise HTTPException(400, "not a readable image")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return _store(np.asarray(im))


@app.get("/api/images/{image_id}.png")
def image_png(image_id: str) -> Response:
    g = (seg.to_float_gray(_get(image_id)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(g).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/api/images/{image_id}/stats")
def stats(image_id: str) -> dict:
    return seg.image_stats(_get(image_id))


@app.post("/api/images/{image_id}/segment")
def run_segment(image_id: str, params: seg.SegmentParams) -> dict:
    labels = seg.segment(_get(image_id), params)
    return {
        "width": int(labels.shape[1]),
        "height": int(labels.shape[0]),
        # uint16 little-endian, base64: compact and easy to turn into a Uint16Array in the browser
        "labels_b64": base64.b64encode(labels.astype("<u2").tobytes()).decode(),
        "metrics": seg.evaluate(labels),
    }


class AgentRequest(BaseModel):
    goal: str = ""


@app.post("/api/images/{image_id}/agent")
def run_agent(image_id: str, req: AgentRequest, client=Depends(get_client)) -> dict:
    try:
        result = propose(client, Session(image=_get(image_id)), req.goal)
    except AgentError as e:
        raise HTTPException(502, str(e))
    except anthropic.AuthenticationError:
        raise HTTPException(503, "Anthropic credentials were rejected.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Anthropic API, try again shortly.")
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Anthropic API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach the Anthropic API.")
    return {"proposal": result.proposal.model_dump(), "trace": result.trace, "trials": result.trials}


@app.get("/api/defaults")
def defaults() -> dict:
    return seg.DEFAULT_PARAMS.model_dump()


# serve the built React app (frontend/dist) when it exists
_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
