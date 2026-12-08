"""recall_output: the way back to output that trimming removed.

When the history grows past its budget, old tool output is replaced with
a short note (context.py). For a command or a sub-agent's answer,
repeating the call is slow or costly, so the text is kept and the note
gives its number. This tool returns it, whole or a range of its lines.

It only reads what loopsmith already holds, so it needs no approval and
runs nothing: not on this machine and not in the sandbox (decision 72).
"""

from loopsmith.context import TrimmedOutputs
from loopsmith.tools.base import Tool, ToolError
from loopsmith.tools.files import capped, line_range, optional_line

RECALL_TOOL_NAME = "recall_output"


def _output_number(args: dict) -> int:
    value = args.get("id")
    # JSON has one kind of number, so 3 can arrive as 3.0; and in Python
    # True is an int, so bool is refused by name (as in optional_line).
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError("Argument 'id' must be the number of a kept output, such as 1.")
    return value


def recall_output_tool(outputs: TrimmedOutputs) -> Tool:
    def run(args: dict) -> str:
        number = _output_number(args)
        start = optional_line(args, "start_line")
        end = optional_line(args, "end_line")
        kept = outputs.get(number)
        if kept is None:
            if len(outputs) == 0:
                raise ToolError("No output has been trimmed yet, so there is nothing to recall.")
            raise ToolError(f"There is no output {number}. Outputs 1 to {len(outputs)} are kept.")
        tool_name, text = kept
        name = f"output {number}, from {tool_name}"
        if start is None and end is None:
            return f"[{name}]\n{capped(text)}"
        return line_range(text, start or 1, end, name)

    return Tool(
        name=RECALL_TOOL_NAME,
        description=(
            "Show again the output of an earlier run_command or delegate call "
            "that was removed from this conversation to save space. Use the "
            "output number given in the note that replaced it. For long output, "
            "ask for only the lines you need with start_line and end_line."
        ),
        parameters={
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "description": "The output's number, from the note.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line to show, counting from 1. "
                    "Leave out to start at the top.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line to show, included. Leave out to "
                    "show to the end.",
                },
            },
            "required": ["id"],
        },
        run=run,
    )
