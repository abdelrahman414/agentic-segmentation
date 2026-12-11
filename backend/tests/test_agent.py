import pytest

from app import segmentation as seg
from app.agent import AgentError, propose
from app.tools import Session
from fakes import FakeClient, final_proposal, response, text, tool_use


def session():
    return Session(image=seg.synthetic_nuclei(seed=3))


def test_full_loop_runs_tools_and_returns_proposal():
    client = FakeClient([
        response("tool_use", tool_use("t1", "get_image_stats", {})),
        response("tool_use",
                 tool_use("t2", "try_segmentation", {**seg.DEFAULT_PARAMS.model_dump(), "method": "otsu"}),
                 tool_use("t3", "try_segmentation", {**seg.DEFAULT_PARAMS.model_dump(), "method": "watershed"})),
        final_proposal(),
    ])
    result = propose(client, session(), goal="nuclei touch a lot")
    assert result.proposal.params.method == "watershed"
    assert [t["tool"] for t in result.trace] == ["get_image_stats", "try_segmentation", "try_segmentation"]
    assert len(result.trials) == 2
    # both parallel tool results go back in ONE user message
    last_user = client.calls[2]["messages"][-1]
    assert last_user["role"] == "user" and len(last_user["content"]) == 2
    assert "nuclei touch a lot" in client.calls[0]["messages"][0]["content"]


def test_request_shape():
    client = FakeClient([final_proposal()])
    propose(client, session())
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert all(t["strict"] for t in call["tools"])


def test_bad_tool_input_is_reported_to_the_model():
    client = FakeClient([
        response("tool_use", tool_use("t1", "try_segmentation", {**seg.DEFAULT_PARAMS.model_dump(), "sigma": 99})),
        final_proposal(),
    ])
    result = propose(client, session())
    assert result.trace[0]["is_error"] is True
    assert client.calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_invalid_proposal_raises():
    client = FakeClient([response("end_turn", text('{"params": {"method": "otsu"}}'))])
    with pytest.raises(AgentError):
        propose(client, session())


def test_refusal_raises():
    with pytest.raises(AgentError):
        propose(FakeClient([response("refusal")]), session())


def test_gives_up_after_max_turns():
    loop = [response("tool_use", tool_use(f"t{i}", "get_image_stats", {})) for i in range(20)]
    with pytest.raises(AgentError, match="No proposal"):
        propose(FakeClient(loop), session())
