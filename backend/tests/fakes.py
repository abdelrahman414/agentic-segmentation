"""A fake Anthropic client that replays scripted responses: tests the agent loop with no network."""
import json
from types import SimpleNamespace as NS


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def response(stop_reason, *blocks):
    return NS(stop_reason=stop_reason, content=list(blocks))


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # copy messages: the agent mutates the list after the call
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


GOOD_PARAMS = {"method": "watershed", "sigma": 1.0, "min_size": 30, "block_size": 51, "min_distance": 7}


def final_proposal(params=GOOD_PARAMS, count=35):
    return response("end_turn", text(json.dumps({
        "params": params, "expected_object_count": count,
        "rationale": "Watershed splits touching nuclei.", "check_by_eye": ["dim nuclei at the left edge"],
    })))
