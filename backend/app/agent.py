"""The agent: Claude looks at the image through typed tools, tries a few settings,
and returns ONE structured proposal. It never applies anything: the scientist does.

A manual tool-use loop (instead of the SDK's beta tool runner) so every step is
visible, logged for the UI, and easy to test with a fake client.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError

from .segmentation import SegmentParams
from .tools import Session, execute_tool, inline_schema, tool_definitions

MODEL = "claude-opus-5-5"
MAX_TURNS = 8

SYSTEM = """You help a biologist segment cell nuclei in a fluorescence microscopy image.

Work like this:
1. Call get_image_stats.
2. Call try_segmentation with a few different settings (at most 4 trials). Compare the
   indicators: a good result has few suspected_merged nuclei, low area_cv, solidity above
   0.9, and an object count that fits the rough estimate.
3. Answer with one proposal in the required JSON format.

You only propose. The scientist sees your trials and decides whether to apply them, so
explain the trade-off in plain words and name anything they should check by eye."""


class Proposal(BaseModel):
    """The agent's final answer (structured output). Shown to the user as a card."""

    model_config = ConfigDict(extra="forbid")

    params: SegmentParams
    expected_object_count: int
    rationale: str
    check_by_eye: list[str]


class AgentError(RuntimeError):
    pass


@dataclass
class AgentResult:
    proposal: Proposal
    trace: list[dict] = field(default_factory=list)   # every tool call, for transparency
    trials: list[dict] = field(default_factory=list)


def propose(client, session: Session, goal: str = "", model: str = MODEL) -> AgentResult:
    """Run the agent loop. `client` is an anthropic.Anthropic() (or a fake in tests)."""
    user = "Propose segmentation parameters for this image."
    if goal.strip():
        user += f"\nThe scientist adds: {goal.strip()}"
    messages: list[dict] = [{"role": "user", "content": user}]
    trace: list[dict] = []

    for _ in range(MAX_TURNS):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            tools=tool_definitions(),
            messages=messages,
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": inline_schema(Proposal)},
            },
            # if this model declines a request, the API retries it on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

        if response.stop_reason == "refusal":
            raise AgentError("The model declined this request.")
        if response.stop_reason == "max_tokens":
            raise AgentError("The model ran out of output tokens.")

        # keep the whole assistant turn (thinking + tool calls) exactly as returned
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                text, is_error = execute_tool(session, block.name, block.input)
                trace.append({"tool": block.name, "input": block.input,
                              "output": text, "is_error": is_error})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": text, "is_error": is_error})
            messages.append({"role": "user", "content": results})  # all results in ONE message
            continue

        # end_turn: the final text block is JSON matching the Proposal schema
        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            proposal = Proposal.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as e:
            raise AgentError(f"Proposal did not validate: {e}") from e
        return AgentResult(proposal=proposal, trace=trace, trials=session.trials)

    raise AgentError(f"No proposal after {MAX_TURNS} turns.")
