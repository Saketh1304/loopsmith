"""What a task is: a folder with the issue, the starting project, the hidden
tests and a reference fix (decision 94). benchmark/README.md describes it for
the person writing one.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from benchmark.files import files_under

TASKS_FOLDER = Path(__file__).resolve().parent / "tasks"

# The scorer takes this folder from the agent's result and nothing else
# (decision 97), so a fix must fit in it too.
MAIN = "src/main/"
TESTS = "src/test/"

EXPECTED_FILE = "expected.json"

# JUnit's own marks for a test method. Not @SpringBootTest and the like,
# which stand on a class and do not make anything in it a test.
TEST_ANNOTATION = re.compile(r"@(Test|ParameterizedTest|RepeatedTest|TestFactory)\b")


class TaskError(Exception):
    """The task itself is wrong or was not checked: never the agent's fault."""


@dataclass(frozen=True)
class Expected:
    """Which tests the reference fix makes pass, as `check` found them.

    Benchmarks such as SWE-bench call these two lists FAIL_TO_PASS and
    PASS_TO_PASS. The first shows the task was done; the second shows that
    nothing else broke.
    """

    starts_passing: tuple[str, ...]
    keeps_passing: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return self.starts_passing + self.keeps_passing


@dataclass(frozen=True)
class Task:
    name: str
    folder: Path

    @property
    def project(self) -> Path:
        return self.folder / "project"

    @property
    def hidden(self) -> Path:
        return self.folder / "hidden"

    @property
    def fix(self) -> Path:
        return self.folder / "fix"

    @property
    def issue(self) -> str:
        """What the agent is told, like the text of a GitHub issue."""
        return (self.folder / "issue.md").read_text(encoding="utf-8").strip()

    def hidden_classes(self) -> dict[str, bool]:
        """Each class in hidden/, such as "shop.OrderTest", and whether it
        has tests of its own (a helper class does not)."""
        classes = {}
        for relative, content in files_under(self.hidden):
            if relative.startswith(f"{TESTS}java/") and relative.endswith(".java"):
                name = relative.removeprefix(f"{TESTS}java/").removesuffix(".java")
                text = content.decode("utf-8", errors="replace")
                has_tests = TEST_ANNOTATION.search(text) is not None
                classes[name.replace("/", ".")] = has_tests
        return classes

    def is_hidden(self, test: str) -> bool:
        """Whether a test, such as "shop.OrderTest.rejectsZero", is one of the
        hidden ones. A nested class is written shop.OrderTest$Inner."""
        return any(test.startswith((f"{name}.", f"{name}$")) for name in self.hidden_classes())

    def problems(self) -> list[str]:
        """What is wrong with the folder, before anything is run."""
        found = []
        issue = self.folder / "issue.md"
        if not issue.is_file() or not self.issue:
            found.append("issue.md is missing or empty")
        if not (self.project / "pom.xml").is_file():
            found.append("project/pom.xml is missing")
        for folder, allowed in ((self.hidden, TESTS), (self.fix, MAIN)):
            paths = [relative for relative, _ in files_under(folder)]
            if not paths:
                found.append(f"{folder.name}/ is missing or empty")
            outside = [path for path in paths if not path.startswith(allowed)]
            if outside:
                found.append(f"{folder.name}/ may only hold {allowed}, not {', '.join(outside)}")
        if not found and not any(self.hidden_classes().values()):
            found.append("hidden/ has no class with a @Test in it")
        return found

    def fingerprint(self) -> str:
        """Changes whenever a file that decides the result changes."""
        digest = hashlib.sha256()
        for folder in (self.project, self.hidden, self.fix):
            for relative, content in files_under(folder):
                digest.update(f"{folder.name}/{relative}".encode("utf-8") + b"\0" + content + b"\0")
        return digest.hexdigest()[:16]

    def save_expected(self, expected: Expected) -> None:
        data = {
            "about": "Written by `python -m benchmark check`. Do not edit.",
            "fingerprint": self.fingerprint(),
            "starts_passing": expected.starts_passing,
            "keeps_passing": expected.keeps_passing,
        }
        text = json.dumps(data, indent=2) + "\n"
        (self.folder / EXPECTED_FILE).write_text(text, encoding="utf-8", newline="\n")

    def expected(self) -> Expected:
        """What `check` found. Raises TaskError if the task was never checked,
        or was changed since: a score against old results means nothing."""
        path = self.folder / EXPECTED_FILE
        if not path.is_file():
            raise TaskError(f"{self.name} has not been checked yet: python -m benchmark check")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["fingerprint"] != self.fingerprint():
            raise TaskError(f"{self.name} changed since its check: python -m benchmark check")
        return Expected(tuple(data["starts_passing"]), tuple(data["keeps_passing"]))


def load_tasks(names: list[str] | None = None, folder: Path = TASKS_FOLDER) -> list[Task]:
    """The named tasks, or all of them. Raises TaskError for an unknown name."""
    known = {}
    if folder.is_dir():
        known = {path.name: Task(path.name, path) for path in sorted(folder.iterdir()) if path.is_dir()}
    unknown = [name for name in names or [] if name not in known]
    if unknown:
        raise TaskError(f"no task named {', '.join(unknown)} in {folder}")
    if not known:
        raise TaskError(f"there are no tasks in {folder} yet; benchmark/README.md says how to add one")
    return [known[name] for name in names] if names else list(known.values())
