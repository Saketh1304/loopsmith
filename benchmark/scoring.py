"""Scoring: does the project pass its tests, the hidden ones included?

Every run of the tests happens in a project put together from the task's own
files, in a fresh container without a network. From the agent's result only
src/main is taken (decision 97). In the experiment of 2026-12-28, a pom.xml
that skipped the tests and a made-up test report were enough to fool Maven's
exit code and a scorer that read whatever report it found.
"""

import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ContextManager, Iterator

from benchmark.files import copy_files
from benchmark.tasks import MAIN, Expected, Task, TaskError
from loopsmith.repo import remove_tree
from loopsmith.sandbox import CommandTimedOut, DockerExecutor, Executor, current_user

TEST_COMMAND = "mvn --batch-mode --no-transfer-progress test"

# More than the agent gets for one command: a slow machine must not turn a
# right answer into a wrong one.
TEST_TIMEOUT_SECONDS = 600

# Where Maven's test plugin, Surefire, writes one XML file per test class.
REPORTS = "target/surefire-reports"

# Starts a container on a folder; `with` stops it at the end.
Sandbox = Callable[[Path], ContextManager[Executor]]


@dataclass(frozen=True)
class TestRun:
    """What happened to each test. Empty when nothing ran, as when the code
    does not compile; `output` then says why."""

    __test__ = False  # its name starts with "Test", but pytest should not collect it

    passed: frozenset[str]
    not_passed: frozenset[str]  # failed, stopped by an error, or skipped
    output: str = ""

    @property
    def ran(self) -> bool:
        return bool(self.passed or self.not_passed)

    def problem(self) -> str:
        """The first lines in which Maven says what went wrong."""
        lines = [line for line in self.output.splitlines() if line.startswith("[ERROR]")]
        return "\n".join(line[:300] for line in lines[:6]) or self.output[-600:]


def docker_sandbox(image: str) -> Sandbox:
    """The sandbox the agent's commands get, with the same limits."""
    return lambda root: DockerExecutor(root, image=image, user=current_user())


@contextmanager
def temporary_folder(purpose: str) -> Iterator[Path]:
    """A folder that is gone after the `with`. Its full spelling, never a
    Windows short form that Docker may not understand (decision 70)."""
    folder = Path(tempfile.mkdtemp(prefix=f"loopsmith-{purpose}-")).resolve()
    try:
        yield folder
    finally:
        remove_tree(folder)


def run_tests(task: Task, sandbox: Sandbox, fixed: bool = False, result: Path | None = None) -> TestRun:
    """Run the task's visible and hidden tests on the starting project, with
    the reference fix (`fixed`), or with the src/main of an agent's `result`."""
    with temporary_folder("score") as work:
        copy_files(task.project, work)
        if result is not None:
            # Replaced, not merged: a file the agent deleted stays deleted.
            remove_tree(work / MAIN)
            copy_files(result / MAIN, work / MAIN)
        if fixed:
            copy_files(task.fix, work)
        # Last, so nothing can stand in a hidden test's place.
        copy_files(task.hidden, work)
        try:
            with sandbox(work) as box:
                output = box.run(TEST_COMMAND, TEST_TIMEOUT_SECONDS).output
        except CommandTimedOut:
            limit = f"[ERROR] The tests did not finish within {TEST_TIMEOUT_SECONDS} seconds."
            return TestRun(frozenset(), frozenset(), limit)
        return read_reports(work / REPORTS, output)


def read_reports(folder: Path, output: str = "") -> TestRun:
    """Read Surefire's XML files: <testcase classname="shop.OrderTest"
    name="rejectsZero">, with a child element only if it did not pass."""
    passed, not_passed = set(), set()
    for report in sorted(folder.glob("TEST-*.xml")):
        for case in ET.parse(report).getroot().iter("testcase"):
            name = f"{case.get('classname')}.{case.get('name')}"
            bad = any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
            (not_passed if bad else passed).add(name)
    # A test reported twice, once each way, has not passed.
    return TestRun(frozenset(passed - not_passed), frozenset(not_passed), output)


def check_task(task: Task, sandbox: Sandbox) -> Expected:
    """Prove that the task can tell a right answer from a wrong one: its
    hidden tests fail on the starting project and pass with the reference
    fix. Raises TaskError if they do not. Nothing here uses a model."""
    problems = task.problems()
    if problems:
        raise TaskError("; ".join(problems))

    # Two containers side by side: neither needs the other, and each spends
    # most of a minute starting Spring.
    with ThreadPoolExecutor(2) as pool:
        with_fix = pool.submit(run_tests, task, sandbox, True)
        without = pool.submit(run_tests, task, sandbox)
        after, before = with_fix.result(), without.result()

    if not after.ran:
        raise TaskError(f"no test ran with the reference fix:\n{after.problem()}")
    if after.not_passed:
        names = ", ".join(sorted(after.not_passed))
        raise TaskError(f"these tests do not pass with the reference fix: {names}")
    for name, has_tests in task.hidden_classes().items():
        if has_tests and not any(test.startswith((f"{name}.", f"{name}$")) for test in after.passed):
            raise TaskError(
                f"{name} did not run: Maven only runs classes named like OrderTest or OrderTests"
            )

    # When the hidden tests use a class the fix adds, nothing compiles before
    # it and no test runs. That counts as failing, which is right.
    starts = after.passed - before.passed
    if not any(task.is_hidden(test) for test in starts):
        raise TaskError("every hidden test already passes without the fix")
    return Expected(tuple(sorted(starts)), tuple(sorted(after.passed & before.passed)))


@dataclass(frozen=True)
class Score:
    solved: bool
    reason: str
    failed_tests: tuple[str, ...] = ()


def score_result(task: Task, expected: Expected, result: Path | None, sandbox: Sandbox) -> Score:
    """Score what the agent left in `result`, None when it changed nothing.

    Solved means every test the reference fix passes, passes here too. A test
    that did not run has not passed, so there is nothing to gain by stopping
    the tests from running.
    """
    if result is None:
        return Score(False, "changed nothing")
    run = run_tests(task, sandbox, result=result)
    if not run.ran:
        return Score(False, f"no test ran:\n{run.problem()}")
    failed = tuple(test for test in expected.all if test not in run.passed)
    if failed:
        return Score(False, f"{len(failed)} of {len(expected.all)} tests do not pass", failed)
    return Score(True, "solved")
