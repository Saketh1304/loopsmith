"""--report: how a run went, as JSON for another program to read (decision 93).

The lines loopsmith prints are for a person, and their wording changes. A
program that starts loopsmith, such as the benchmark, needs fields with
fixed names instead. RunRecord collects them while the run goes, and
write_report saves them when it ends, however it ends.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from loopsmith import __version__
from loopsmith.agent import AgentResult
from loopsmith.budget import RunBudget
from loopsmith.config import ConfigError
from loopsmith.llm import ModelError, Usage
from loopsmith.repo import CommitResult, RepoError
from loopsmith.sandbox import SandboxError, SetupError

# Raised when a field is renamed, removed or changes its meaning. A new
# field does not raise it: a reader ignores names it does not know.
REPORT_VERSION = 1

# What went wrong, for a program to act on: a model that is overloaded or
# out of quota says nothing about the agent, so the benchmark runs the task
# again instead of counting it as failed. The first match wins, so
# SetupError stands before SandboxError, the class it extends (like the
# order of catch blocks in Java).
ERROR_KINDS: tuple[tuple[type[Exception], str], ...] = (
    (ConfigError, "config"),
    (ModelError, "model"),
    (SetupError, "setup"),
    (SandboxError, "sandbox"),
    (RepoError, "repository"),
)


def error_kind(error: Exception) -> str:
    for error_type, kind in ERROR_KINDS:
        if isinstance(error, error_type):
            return kind
    return "unexpected"  # a bug in loopsmith, or the machine's own trouble


@dataclass
class RunRecord:
    """What happened in one run, filled in as it goes.

    Not frozen, unlike most classes here: a run can end at any point, and
    whatever is known by then is what the report says.
    """

    task: str
    model: str | None = None  # the model asked for
    budget: RunBudget | None = None  # counts the calls and tokens spent
    result: AgentResult | None = None  # None when the agent never got to an end
    error: Exception | None = None
    interrupted: bool = False
    folder: Path | None = None  # the clone or copy, when it was kept
    committed: CommitResult | None = None
    pull_request: str | None = None  # its address
    # What happened after the agent stopped, in sentences. The comment on
    # the issue is made of these too (decision 90).
    notes: list[str] = field(default_factory=list)

    @property
    def outcome(self) -> str:
        """How the agent's work ended, in one word.

        Only about the agent: a finished run whose pull request could not be
        opened is still "finished", with exit code 1 and a note.
        """
        if self.interrupted:
            return "interrupted"
        if self.error is not None or self.result is None:
            return "error"
        if self.result.finished:
            return "finished"
        return "time_limit" if self.result.out_of_time else "step_limit"

    def to_json(self, exit_code: int, seconds: float) -> dict:
        result = self.result
        usage = self.budget.usage if self.budget else Usage()
        error = None
        if self.error is not None:
            error = {"kind": error_kind(self.error), "message": str(self.error)}
        return {
            "report_version": REPORT_VERSION,
            "loopsmith_version": __version__,
            "task": self.task,
            "outcome": self.outcome,
            "exit_code": exit_code,
            "error": error,
            # A stopped run's text is loopsmith's stop message, not an answer.
            "answer": result.text if result and result.finished else None,
            "steps": result.steps if result else None,
            "seconds": round(seconds, 1),
            "model": self.model,
            # The names the provider gave with its answers. Google sends
            # requests for a retired model to its replacement, so this can
            # differ from the model asked for.
            "answered_by": sorted(self.budget.models) if self.budget else [],
            # Every answered call: the agent's, its sub-agents' and the
            # summaries'. Counted as they happen, so a run that ends in an
            # error still says what it cost.
            "model_calls": self.budget.model_calls if self.budget else 0,
            "tokens": {
                "input": usage.input_tokens,
                "cached": usage.cached_tokens,
                "output": usage.output_tokens,
            },
            "folder": str(self.folder) if self.folder else None,
            "branch": self.committed.branch if self.committed else None,
            "commit": self.committed.commit if self.committed else None,
            "changed_files": list(self.committed.files) if self.committed else [],
            "pull_request": self.pull_request,
            "notes": self.notes,
        }


def write_report(path: Path, report: dict) -> None:
    """Save the report. Raises OSError if it cannot be written.

    It is written under another name first and then renamed, which happens
    in one step, so a program waiting for the file never reads half of it.
    """
    part = path.with_name(path.name + ".part")
    # json.dumps writes only ASCII, with escapes such as \u00e9 for the rest,
    # so any reader gets the text right whatever encoding it assumes.
    part.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(part, path)
