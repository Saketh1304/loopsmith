"""A tool that runs shell commands in the workspace.

This is the most powerful and the most dangerous tool, so it always needs
approval and runs with a time limit. Where the command actually runs is
up to an executor (see loopsmith.sandbox): on this machine by default.
This file only decides what the model is told about it.
"""

from loopsmith.budget import RunBudget
from loopsmith.sandbox import CommandTimedOut, Executor, LocalExecutor
from loopsmith.tools.base import Tool, ToolError, require_string
from loopsmith.tools.files import Workspace

DEFAULT_TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 20_000

# With less time than this left in the run, a command is not started: it
# would almost certainly be cut off, and in the sandbox a cut-off command
# also costs a fresh container (decision 50).
MIN_COMMAND_SECONDS = 5


def _shorten(output: str) -> str:
    """Keep the start and the end of long output.

    Errors and test summaries are usually at the end, and the command's
    first lines say what ran, so both ends are worth keeping.
    """
    if len(output) <= MAX_OUTPUT_CHARS:
        return output
    half = MAX_OUTPUT_CHARS // 2
    omitted = len(output) - MAX_OUTPUT_CHARS
    return f"{output[:half]}\n[... {omitted} characters left out ...]\n{output[-half:]}"


def run_command_tool(
    workspace: Workspace,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    executor: Executor | None = None,
    budget: RunBudget | None = None,
) -> Tool:
    # The same injection-with-a-default as GeminiClient's transport: real
    # use gets this machine, a test or the sandbox passes its own.
    runner = executor if executor is not None else LocalExecutor(workspace.root)

    def preview(args: dict) -> str:
        return f"Run command: {require_string(args, 'command')}"

    def time_limit_for_this_command() -> int:
        """The usual limit, or less when the run's deadline is closer
        (decision 74). Raises ToolError when too little time is left."""
        time_left = budget.time_left() if budget is not None else None
        if time_left is None or time_left >= timeout_seconds:
            return timeout_seconds
        if time_left < MIN_COMMAND_SECONDS:
            raise ToolError(
                "The command was not run: the run's time limit has almost run out."
            )
        return int(time_left)

    def run(args: dict) -> str:
        command = require_string(args, "command")
        limit = time_limit_for_this_command()
        try:
            result = runner.run(command, limit)
        except CommandTimedOut:
            if limit < timeout_seconds:
                raise ToolError(
                    f"The command was stopped after {limit} seconds, when the run's "
                    "time limit ran out."
                ) from None
            raise ToolError(
                f"The command did not finish within {timeout_seconds} seconds "
                "and was stopped. Do not run servers or commands that wait for input."
            ) from None

        output = _shorten(result.output).strip() or "(no output)"
        # A non-zero exit code is a normal result, not a tool error: the
        # model needs to read a failing test's output to fix the code.
        return f"exit code: {result.exit_code}\n{output}"

    return Tool(
        name="run_command",
        description=(
            "Run a shell command in the project folder and return its exit "
            f"code and output. Commands are stopped after {timeout_seconds} "
            "seconds and cannot read keyboard input. Use this to run tests."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command line to run.",
                }
            },
            "required": ["command"],
        },
        run=run,
        preview=preview,
    )
