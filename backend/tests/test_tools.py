import json

from app import segmentation as seg
from app.tools import Session, execute_tool, tool_definitions


def session():
    return Session(image=seg.synthetic_nuclei(seed=2))


def test_definitions_are_strict_and_closed():
    for d in tool_definitions():
        assert d["strict"] is True
        assert d["input_schema"]["additionalProperties"] is False
        assert "$ref" not in json.dumps(d)


def test_try_segmentation_logs_a_trial():
    s = session()
    out, err = execute_tool(s, "try_segmentation", seg.DEFAULT_PARAMS.model_dump())
    assert not err and json.loads(out)["trial"] == 1
    assert len(s.trials) == 1


def test_out_of_range_input_comes_back_as_error_not_exception():
    out, err = execute_tool(session(), "try_segmentation", {**seg.DEFAULT_PARAMS.model_dump(), "block_size": 4})
    assert err and "block_size" in out


def test_unknown_tool():
    out, err = execute_tool(session(), "delete_everything", {})
    assert err and "Unknown tool" in out
