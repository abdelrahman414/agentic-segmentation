"""Typed tools the agent can call.

Each tool = a Pydantic input model + a Python function. The JSON schema sent to
Claude is generated from the same model, so the schema and the validation can
never drift apart. Tools only *measure*; none of them changes what the user sees.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from . import segmentation as seg


def inline_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema with every $ref resolved and titles removed (compact, strict-ready)."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(raw)


class NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class Session:
    """What the tools can see: one image, plus a log of every trial (shown to the user)."""

    image: np.ndarray
    trials: list[dict] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    run: Callable[[Session, BaseModel], dict]

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": inline_schema(self.input_model),
            "strict": True,  # Claude's arguments are guaranteed to match the schema
        }


def _stats(session: Session, _: NoInput) -> dict:
    return seg.image_stats(session.image)


def _try(session: Session, p: seg.SegmentParams) -> dict:
    metrics = seg.evaluate(seg.segment(session.image, p))
    session.trials.append({"params": p.model_dump(), "metrics": metrics})
    return {"trial": len(session.trials), **metrics}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "get_image_stats",
            "Measure the image: size, contrast, noise, background unevenness and a rough "
            "object count/size from a plain Otsu threshold. Call this first.",
            NoInput,
            _stats,
        ),
        Tool(
            "try_segmentation",
            "Run one segmentation with the given parameters and return quality indicators "
            "(object count, median area, area spread, solidity, suspected merged nuclei). "
            "Does not change the user's view. Ranges: sigma 0-10, min_size 0-5000, "
            "block_size odd 3-301 (only used by 'local'), min_distance 1-100 (only used by 'watershed').",
            seg.SegmentParams,
            _try,
        ),
    ]
}


def tool_definitions() -> list[dict]:
    return [t.definition() for t in TOOLS.values()]


def execute_tool(session: Session, name: str, raw_input: dict) -> tuple[str, bool]:
    """Validate and run one tool call. Returns (json_text, is_error).

    Errors are returned to the model as text (is_error=True) instead of crashing the
    loop, so the agent can read the message and correct itself.
    """
    tool = TOOLS.get(name)
    if tool is None:
        return f"Unknown tool: {name}", True
    try:
        args = tool.input_model.model_validate(raw_input)
    except ValidationError as e:
        msgs = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return f"Invalid input: {msgs}", True
    try:
        return json.dumps(tool.run(session, args)), False
    except Exception as e:  # a tool failure is information for the agent, not a server crash
        return f"Tool failed: {type(e).__name__}: {e}", True
