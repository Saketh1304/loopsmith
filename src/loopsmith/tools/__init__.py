"""Tools: the actions the agent can take."""

from loopsmith.budget import RunBudget
from loopsmith.sandbox import Executor
from loopsmith.tools.base import Tool, ToolError
from loopsmith.tools.files import (
    Workspace,
    edit_file_tool,
    list_files_tool,
    read_file_tool,
    write_file_tool,
)
from loopsmith.tools.shell import DEFAULT_TIMEOUT_SECONDS, run_command_tool

__all__ = ["Tool", "ToolError", "Workspace", "default_tools", "research_tools"]


def default_tools(
    workspace: Workspace,
    executor: Executor | None = None,
    budget: RunBudget | None = None,
    command_timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[Tool]:
    """Every tool the main agent has. `executor` says where run_command
    runs its commands; None means on this machine. `budget` holds the
    run's deadline, which shortens a command's time limit near the end.
    `command_timeout` is that limit, in seconds, the rest of the time."""
    return [
        list_files_tool(workspace),
        read_file_tool(workspace),
        edit_file_tool(workspace),
        write_file_tool(workspace),
        run_command_tool(workspace, command_timeout, executor, budget),
    ]


def research_tools(workspace: Workspace) -> list[Tool]:
    """The tools that only look and never change anything."""
    return [list_files_tool(workspace), read_file_tool(workspace)]
