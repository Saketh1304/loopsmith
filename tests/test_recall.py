"""Tests for recall_output, the tool that gives back trimmed output."""

import pytest

from loopsmith.context import TrimmedOutputs
from loopsmith.tools import ToolError
from loopsmith.tools.recall import recall_output_tool

TEST_OUTPUT = "\n".join(f"line {n}" for n in range(1, 11)) + "\n"


def tool_with(*texts: str):
    outputs = TrimmedOutputs()
    for text in texts:
        outputs.add("run_command", text)
    return recall_output_tool(outputs)


def test_the_whole_output_comes_back_under_a_header():
    tool = tool_with("first", TEST_OUTPUT)

    assert tool.run({"id": 2}) == f"[output 2, from run_command]\n{TEST_OUTPUT}"


def test_a_range_of_lines_comes_back_with_where_they_are():
    tool = tool_with(TEST_OUTPUT)

    text = tool.run({"id": 1, "start_line": 3, "end_line": 4})

    assert text == "[output 1, from run_command: lines 3 to 4 of 10]\nline 3\nline 4\n"


def test_a_whole_number_sent_as_a_float_is_accepted():
    # JSON has one kind of number, so a model can send 1 as 1.0.
    assert tool_with("first").run({"id": 1.0}) == "[output 1, from run_command]\nfirst"


def test_an_unknown_number_says_which_outputs_exist():
    with pytest.raises(ToolError, match="There is no output 5. Outputs 1 to 2 are kept."):
        tool_with("a", "b").run({"id": 5})


def test_asking_before_anything_was_trimmed_says_so():
    with pytest.raises(ToolError, match="No output has been trimmed yet"):
        tool_with().run({"id": 1})


@pytest.mark.parametrize("bad", [None, "1", True, 1.5])
def test_the_id_must_be_a_whole_number(bad):
    with pytest.raises(ToolError, match="Argument 'id' must be the number"):
        tool_with("a").run({"id": bad})


def test_it_only_reads_so_it_never_asks_for_approval():
    assert not tool_with("a").needs_approval
