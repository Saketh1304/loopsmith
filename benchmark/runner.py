"""Running loopsmith on the tasks and keeping the results.

loopsmith is started as a separate process, exactly as a user starts it, and
says how the run went in its --report file (decisions 93 and 94).
"""

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from benchmark.files import copy_files
from benchmark.scoring import Sandbox, score_result, temporary_folder
from benchmark.tasks import Task, TaskError
from loopsmith.config import MODEL_VAR
from loopsmith.repo import remove_tree, run_git

# loopsmith is started here, so it finds the .env with the key as usual. The
# harness itself never reads the key.
START_FOLDER = Path(__file__).resolve().parent.parent

# Trouble that says nothing about the agent: an overloaded model, a used-up
# quota, Docker not running. Such a try is not counted, and can be run again.
# "unexpected", a bug in loopsmith, is not in the list: a user would have
# been let down too.
NOT_THE_AGENT = {"config", "model", "setup", "sandbox", "repository"}

# After this many tries in a row that could not be counted, the next one
# would only cost more time and quota for nothing.
MAX_UNCOUNTED_IN_A_ROW = 2

# How long loopsmith may take past its own time limit, to clone, to finish a
# last command and to commit, before it is stopped from outside.
GRACE_SECONDS = 600


@dataclass(frozen=True)
class Settings:
    """How loopsmith is run. Saved with the results: numbers from different
    settings cannot be compared."""

    model: str
    image: str
    tries: int = 3
    max_steps: int = 30
    time_limit: int = 15  # minutes
    command_timeout: int = 180  # seconds
    context_budget: int | None = None  # None means loopsmith's default


@dataclass(frozen=True)
class Try:
    """One run of loopsmith on one task, and its score."""

    task: str
    number: int
    status: str  # "solved", "failed" or "not counted"
    reason: str
    failed_tests: tuple[str, ...]
    report: dict | None  # loopsmith's own, None if it wrote none


# (what to run, where its output goes, seconds) -> nothing; the report file
# says how it went. Tests put a stand-in here.
Launcher = Callable[[list[str], Path, int, dict[str, str]], None]


def launch(command: list[str], log: Path, timeout_seconds: int, env: dict[str, str]) -> None:
    with log.open("wb") as output:
        try:
            subprocess.run(
                command,
                cwd=START_FOLDER,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            output.write(b"\n[stopped by the benchmark: far past its time limit]\n")


def loopsmith_command(task: Task, repo: Path, report: Path, settings: Settings) -> list[str]:
    command = [
        sys.executable, "-m", "loopsmith",
        "--repo", str(repo),
        "--sandbox-image", settings.image,
        "--yes",
        "--max-steps", str(settings.max_steps),
        "--time-limit", str(settings.time_limit),
        "--command-timeout", str(settings.command_timeout),
        "--report", str(report),
    ]  # fmt: skip
    if settings.context_budget is not None:
        command += ["--context-budget", str(settings.context_budget)]
    # After "--" everything is the task, even an issue that starts with "-".
    return [*command, "--", task.issue]


def make_repository(task: Task, folder: Path) -> None:
    """The starting project as a git repository with one commit, which is all
    the agent gets to see: no hidden tests, no fix, no history of either."""
    copy_files(task.project, folder)
    ignore = folder / ".gitignore"
    if not ignore.exists():
        # Without it, every class file Maven builds would be in the commit.
        ignore.write_bytes(b"target/\n")
    for args in (
        ["init", "--quiet", "--initial-branch", "main"],
        ["-c", "core.autocrlf=false", "add", "--all"],
        ["-c", "user.name=Developer", "-c", "user.email=developer@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "--quiet", "--no-verify", "-m", "Initial commit"],
    ):  # fmt: skip
        code, output = run_git(args, folder, 60)
        if code != 0:
            raise TaskError(f"git could not prepare {task.name}: {output.strip()}")


def run_try(
    task: Task,
    number: int,
    settings: Settings,
    results: Path,
    sandbox: Sandbox,
    launcher: Launcher = launch,
) -> Try:
    """Run loopsmith once on the task and score what it leaves behind.

    The log, the report and the agent's changes are kept in `results`, so a
    failure can be read afterwards.
    """
    name = f"{task.name}-{number}"
    report_file = results / f"{name}.json"
    env = {
        **os.environ,
        MODEL_VAR: settings.model,
        # Its output goes to a file here, and on Windows Python would write
        # that in an old encoding which cannot hold every character.
        "PYTHONUTF8": "1",
    }
    with temporary_folder("task") as repo:
        make_repository(task, repo)
        launcher(
            loopsmith_command(task, repo, report_file, settings),
            results / f"{name}.log",
            settings.time_limit * 60 + GRACE_SECONDS,
            env,
        )

    def result(status: str, reason: str, failed: tuple[str, ...] = ()) -> Try:
        return Try(task.name, number, status, reason, failed, report)

    if not report_file.is_file():
        report = None
        return result("failed", f"loopsmith stopped without a report; see {name}.log")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    clone = Path(report["folder"]) if report["folder"] else None
    try:
        error = report["error"]
        if error is not None and error["kind"] in NOT_THE_AGENT:
            return result("not counted", error["message"])
        if clone is not None:
            _, changes = run_git(["show", "--format=", "HEAD"], clone, 60)
            (results / f"{name}.diff").write_text(changes, encoding="utf-8", newline="\n")
        score = score_result(task, task.expected(), clone, sandbox)
        return result("solved" if score.solved else "failed", score.reason, score.failed_tests)
    finally:
        # Only ever a clone loopsmith made: a wrong path in a report must not
        # delete anything else.
        if clone is not None and clone.name.startswith("loopsmith-clone-"):
            remove_tree(clone)


def run_benchmark(
    tasks: list[Task],
    settings: Settings,
    results: Path,
    sandbox: Sandbox,
    say: Callable[[str], None],
    launcher: Launcher = launch,
) -> list[Try]:
    """Run every task `settings.tries` times. Each result is written down at
    once, so stopping half-way loses nothing.

    All tasks get their first try before any gets a second: a benchmark that
    is stopped early then still says something about every task.
    """
    for task in tasks:
        task.expected()  # raises now, not after an hour of paid runs
    save_json(results / "settings.json", asdict(settings))
    tries: list[Try] = []
    uncounted = 0
    for number in range(1, settings.tries + 1):
        for task in tasks:
            say(f"{task.name}, try {number} of {settings.tries} ...")
            done = run_try(task, number, settings, results, sandbox, launcher)
            tries.append(done)
            with (results / "tries.jsonl").open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(asdict(done)) + "\n")
            say(f"  {done.status}: {done.reason}" if done.status != "solved" else "  solved")
            uncounted = uncounted + 1 if done.status == "not counted" else 0
            if uncounted == MAX_UNCOUNTED_IN_A_ROW:
                say(f"Stopped: {uncounted} tries in a row could not be counted.")
                return tries
    return tries


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def summary(tries: list[Try], settings: Settings) -> str:
    """The results as text: a line per task, then the totals."""
    lines = [f"{'task':<32} {'solved':>8} {'steps':>6} {'tokens in':>10} {'minutes':>8}"]
    for name in dict.fromkeys(done.task for done in tries):  # in order, each once
        counted = [done for done in tries if done.task == name and done.status != "not counted"]
        solved = sum(done.status == "solved" for done in counted)
        steps = average(done.report["steps"] for done in counted if done.report)
        tokens = average(done.report["tokens"]["input"] for done in counted if done.report)
        minutes = average(done.report["seconds"] / 60 for done in counted if done.report)
        lines.append(
            f"{name:<32} {f'{solved} of {len(counted)}':>8} {steps:>6.0f} {tokens:>10,.0f} {minutes:>8.1f}"
        )
    status = Counter(done.status for done in tries)
    counted_total = status["solved"] + status["failed"]
    share = f" ({100 * status['solved'] / counted_total:.0f}%)" if counted_total else ""
    lines += ["", f"solved {status['solved']} of {counted_total} counted tries{share}"]
    if status["not counted"]:
        lines.append(f"not counted, because the agent was not the cause: {status['not counted']}")
    reports = [done.report for done in tries if done.report]
    used = {kind: sum(report["tokens"][kind] for report in reports) for kind in ("input", "cached", "output")}
    lines.append(
        f"tokens: {used['input']:,} in ({used['cached']:,} of them cached), {used['output']:,} out"
    )
    answered = sorted({model for report in reports for model in report["answered_by"]})
    lines.append(f"model asked for: {settings.model}; answered by: {', '.join(answered) or 'nobody'}")
    return "\n".join(lines)


def average(numbers) -> float:
    """The mean, leaving out what is not known (None); 0 when nothing is."""
    known = [number for number in numbers if number is not None]
    return sum(known) / len(known) if known else 0
