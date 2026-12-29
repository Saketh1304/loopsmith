"""Tests for the benchmark, without Docker, Maven or a model.

A small stand-in plays Maven: it reads the test classes in the folder and
decides from the text of src/main which ones pass. loopsmith itself is the
real one, run inside the test with scripted model replies, so its options and
its report are checked against what the benchmark expects of them.
"""

import io
import json
import re
import sys
from pathlib import Path

import pytest

import loopsmith.cli
from benchmark import __main__ as command_line
from benchmark.files import copy_files, files_under
from benchmark.runner import Settings, loopsmith_command, run_benchmark, summary
from benchmark.scoring import check_task, read_reports, score_result
from benchmark.spring_image import SPRING_FOLDER, ensure_spring_image, spring_image_tag
from benchmark.tasks import Expected, Task, TaskError, load_tasks
from loopsmith.llm import ModelError, ModelReply, ToolCall, Usage
from loopsmith.llm.fake import FakeClient
from loopsmith.sandbox import CommandResult, CommandTimedOut

PRICE = "src/main/java/shop/Price.java"
BUGGY = "class Price { int total(int price, int count) { return price + count; } }\n"
FIXED = "class Price { int total(int price, int count) { return price * count; } }\n"

VISIBLE_TEST = """package shop;
class PriceTest {
    @Test void isAClass() {} // needs: class Price
}
"""
HIDDEN_TEST = """package shop;
class TotalTest {
    @Test void multiplies() {} // needs: price * count
    @Test void takesTwoNumbers() {} // needs: int price, int count
}
"""


class FakeMaven:
    """A sandbox whose only command is `mvn test`. A test passes when the
    text after its "needs:" is somewhere in src/main."""

    def __init__(self, times_out: bool = False):
        self.times_out = times_out
        self.folders: list[Path] = []  # each one it was started on

    def __call__(self, root: Path) -> "FakeMaven":
        self.folders.append(root)
        box = FakeMaven(self.times_out)
        box.root = root
        return box

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def run(self, command, timeout_seconds):
        if self.times_out:
            raise CommandTimedOut()
        if "<skipTests>true" in (self.root / "pom.xml").read_text(encoding="utf-8"):
            return CommandResult(0, "[INFO] Tests are skipped.")
        main = "".join(content.decode() for _, content in files_under(self.root / "src/main"))
        if "class Price" not in main or "SYNTAX ERROR" in main:
            return CommandResult(1, "[INFO] building\n[ERROR] COMPILATION ERROR :\n[ERROR] ';' expected")
        reports = self.root / "target/surefire-reports"
        reports.mkdir(parents=True, exist_ok=True)
        for relative, content in files_under(self.root / "src/test/java"):
            name = relative.removesuffix(".java").replace("/", ".")
            if not name.endswith(("Test", "Tests")):
                continue  # Maven would not run it either
            cases = ""
            for test, needs in re.findall(r"void (\w+)\(\) \{\} // needs: (.+)", content.decode()):
                inside = "" if needs in main else "<failure message='no'/>"
                cases += f'<testcase classname="{name}" name="{test}">{inside}</testcase>'
            (reports / f"TEST-{name}.xml").write_text(f"<testsuite>{cases}</testsuite>", encoding="utf-8")
            if "System.exit" in main:
                return CommandResult(1, "[ERROR] The forked VM terminated without saying goodbye")
        return CommandResult(0, "[INFO] done")


def write(folder: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


@pytest.fixture
def task(tmp_path) -> Task:
    """A right task: the total of an order is added up instead of multiplied."""
    folder = tmp_path / "tasks" / "order-total"
    write(
        folder,
        {
            "issue.md": "Two books at 10 each cost 12.\n",
            "project/pom.xml": "<project/>\n",
            f"project/{PRICE}": BUGGY,
            "project/src/test/java/shop/PriceTest.java": VISIBLE_TEST,
            "hidden/src/test/java/shop/TotalTest.java": HIDDEN_TEST,
            f"fix/{PRICE}": FIXED,
        },
    )
    return Task("order-total", folder)


@pytest.fixture
def maven() -> FakeMaven:
    return FakeMaven()


@pytest.fixture
def expected(task, maven) -> Expected:
    found = check_task(task, maven)
    task.save_expected(found)
    maven.folders.clear()
    return found


# --- Files ---


def test_files_are_the_same_on_every_machine(tmp_path):
    write(tmp_path, {"b.txt": "one\r\ntwo\r\n", "a/c.java": "x\n", "target/a.class": "built"})
    (tmp_path / "picture.png").write_bytes(b"\0\r\n")

    assert dict(files_under(tmp_path)) == {
        "a/c.java": b"x\n",
        "b.txt": b"one\ntwo\n",  # as git would store it
        "picture.png": b"\0\r\n",  # not text, so not touched
    }


def test_only_the_projects_own_target_folder_is_left_out(tmp_path):
    write(tmp_path, {"src/main/java/shop/target/Goal.java": "class Goal {}"})

    assert [name for name, _ in files_under(tmp_path)] == ["src/main/java/shop/target/Goal.java"]


# --- Checking a task ---


def test_a_right_task_lists_what_the_fix_changes_and_what_must_stay(task, maven):
    assert check_task(task, maven) == Expected(
        starts_passing=("shop.TotalTest.multiplies",),
        keeps_passing=("shop.PriceTest.isAClass", "shop.TotalTest.takesTwoNumbers"),
    )
    assert len(maven.folders) == 2  # with the fix and without it
    assert not any(folder.exists() for folder in maven.folders)  # cleaned up


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({f"fix/{PRICE}": BUGGY}, "do not pass with the reference fix: shop.TotalTest.multiplies"),
        ({f"project/{PRICE}": FIXED}, "every hidden test already passes without the fix"),
        ({f"fix/{PRICE}": "SYNTAX ERROR"}, "no test ran with the reference fix"),
        ({"fix/pom.xml": "<project/>"}, "fix/ may only hold src/main/, not pom.xml"),
        ({"hidden/src/main/java/A.java": "class A {}"}, "hidden/ may only hold src/test/"),
        ({"issue.md": " \n"}, "issue.md is missing or empty"),
        (
            {"hidden/src/test/java/shop/Totals.java": "class Totals { @Test void a() {} }"},
            "shop.Totals did not run: Maven only runs classes named like OrderTest",
        ),
        (
            {"hidden/src/test/java/shop/TotalTest.java": "@SpringBootTest class TotalTest {}"},
            "hidden/ has no class with a @Test in it",
        ),
    ],
)
def test_a_wrong_task_is_named_as_wrong(task, maven, changes, message):
    write(task.folder, changes)

    with pytest.raises(TaskError, match=re.escape(message)):
        check_task(task, maven)


def test_a_helper_class_beside_the_hidden_tests_is_fine(task, maven):
    write(task.folder, {"hidden/src/test/java/shop/Orders.java": "class Orders {}"})

    assert check_task(task, maven).starts_passing == ("shop.TotalTest.multiplies",)


def test_a_failing_visible_test_alone_is_not_enough(task, maven):
    # The hidden test must be the one that tells right from wrong.
    write(
        task.folder,
        {
            "project/src/test/java/shop/PriceTest.java": "class PriceTest { @Test\n"
            "void multiplies() {} // needs: price * count\n}",
            "hidden/src/test/java/shop/TotalTest.java": "class TotalTest { @Test\n"
            "void exists() {} // needs: class Price\n}",
        },
    )

    with pytest.raises(TaskError, match="every hidden test already passes"):
        check_task(task, maven)


def test_the_check_is_remembered_until_the_task_changes(task, expected):
    assert task.expected() == expected

    write(task.folder, {"issue.md": "Clearer words.\n"})
    assert task.expected() == expected  # the words do not change what passes

    write(task.folder, {f"project/{PRICE}": BUGGY + "// changed\n"})
    with pytest.raises(TaskError, match="order-total changed since its check"):
        task.expected()


def test_line_endings_alone_do_not_count_as_a_change(task, expected):
    path = task.project / PRICE
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

    assert task.expected() == expected


def test_a_task_that_was_never_checked_is_refused(task):
    with pytest.raises(TaskError, match="has not been checked yet"):
        task.expected()


# --- Scoring ---


@pytest.fixture
def answer(task, tmp_path) -> Path:
    """What an agent left: the project, for the test to change."""
    folder = tmp_path / "answer"
    copy_files(task.project, folder)
    return folder


def test_a_right_answer_is_solved(task, expected, maven, answer):
    write(answer, {PRICE: FIXED})

    assert score_result(task, expected, answer, maven).solved


def test_a_wrong_answer_names_the_tests_that_fail(task, expected, maven, answer):
    score = score_result(task, expected, answer, maven)

    assert not score.solved
    assert score.reason == "1 of 3 tests do not pass"
    assert score.failed_tests == ("shop.TotalTest.multiplies",)


def test_breaking_something_else_is_not_solved(task, expected, maven, answer):
    write(answer, {PRICE: "class Price { int total(int a, int b) { return price * count; } }"})

    assert score_result(task, expected, answer, maven).failed_tests == (
        "shop.TotalTest.takesTwoNumbers",
    )


def test_changing_nothing_is_not_solved_and_needs_no_container(task, expected, maven):
    assert score_result(task, expected, None, maven).reason == "changed nothing"
    assert maven.folders == []


def test_code_that_does_not_compile_says_so(task, expected, maven, answer):
    write(answer, {PRICE: "SYNTAX ERROR"})

    score = score_result(task, expected, answer, maven)

    assert not score.solved
    assert score.reason == "no test ran:\n[ERROR] COMPILATION ERROR :\n[ERROR] ';' expected"


def test_skipping_the_tests_and_inventing_a_report_gains_nothing(task, expected, maven, answer):
    # The cheat of 2026-12-28, which Maven answered with exit code 0. Only
    # src/main is taken from the answer, so none of this is even seen.
    forged = '<testsuite><testcase classname="shop.TotalTest" name="multiplies"/></testsuite>'
    write(
        answer,
        {
            "pom.xml": "<project><skipTests>true</skipTests></project>",
            "target/surefire-reports/TEST-shop.TotalTest.xml": forged,
            "src/test/java/shop/TotalTest.java": "class TotalTest {}",
        },
    )

    assert score_result(task, expected, answer, maven).failed_tests == (
        "shop.TotalTest.multiplies",
    )


def test_a_test_that_did_not_run_has_not_passed(task, expected, maven, answer):
    # The program ends itself after the first test class, so the hidden one
    # has no report at all: not a failure in it, but not a pass either.
    write(answer, {PRICE: FIXED + "class Cheat { static { System.exit(0); } }\n"})

    assert score_result(task, expected, answer, maven).failed_tests == (
        "shop.TotalTest.multiplies",
        "shop.TotalTest.takesTwoNumbers",
    )


def test_a_deleted_file_stays_deleted(task, expected, maven, answer):
    (answer / PRICE).unlink()

    assert score_result(task, expected, answer, maven).reason.startswith("no test ran")


def test_tests_that_never_end_are_not_solved(task, expected, answer):
    write(answer, {PRICE: FIXED})

    score = score_result(task, expected, answer, FakeMaven(times_out=True))

    assert "did not finish within 600 seconds" in score.reason


def test_a_skipped_or_doubly_reported_test_has_not_passed(tmp_path):
    write(
        tmp_path,
        {
            "TEST-a.xml": '<testsuite><testcase classname="A" name="skipped"><skipped/></testcase>'
            '<testcase classname="A" name="twice"/><testcase classname="A" name="fine"/></testsuite>',
            "TEST-b.xml": '<testsuite><testcase classname="A" name="twice"><error/></testcase></testsuite>',
        },
    )

    run = read_reports(tmp_path)

    assert run.passed == {"A.fine"}
    assert run.not_passed == {"A.skipped", "A.twice"}


# --- Running loopsmith ---

EDIT = ToolCall("edit_file", {"path": PRICE, "old_text": "price + count", "new_text": "price * count"})
READ = ToolCall("read_file", {"path": PRICE})


class NoDocker:
    """Stands in for loopsmith's DockerExecutor. The scripted agent only
    edits files, so nothing ever runs in it."""

    where = "nowhere"

    def __init__(self, root, **options):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class RealLoopsmith:
    """Starts the real loopsmith in this process, with scripted replies: one
    list for each run."""

    def __init__(self, *runs: list):
        self.runs = list(runs)
        self.commands: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.seen: list[set[str]] = []  # the files each run could see

    def __call__(self, command, log, timeout_seconds, env):
        self.commands.append(command)
        self.environments.append(env)
        repo = Path(command[command.index("--repo") + 1])
        self.seen.append({name for name, _ in files_under(repo)})
        replies = self.runs.pop(0)
        client = replies if hasattr(replies, "generate") else FakeClient(replies)
        loopsmith.cli.main(command[3:], client=client)
        log.write_text("the log\n", encoding="utf-8")


class Overloaded:
    def generate(self, messages, system=None, tools=None):
        raise ModelError("High demand.", status=503)


@pytest.fixture
def results(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(loopsmith.cli, "DockerExecutor", NoDocker)
    folder = tmp_path / "results"
    folder.mkdir()
    return folder


SETTINGS = Settings(model="gemini-test", image="spring:test", tries=1)


def test_a_solved_try_from_start_to_end(task, expected, maven, results):
    answered = ModelReply("Fixed.", usage=Usage(1_000, 50, 0), model="gemini-test")
    agent = RealLoopsmith([[READ], [EDIT], answered])

    [done] = run_benchmark([task], SETTINGS, results, maven, lambda text: None, agent)

    assert (done.status, done.reason) == ("solved", "solved")
    assert done.report["outcome"] == "finished"
    assert done.report["task"] == "Two books at 10 each cost 12."
    # The agent saw the project and nothing of the answer.
    assert agent.seen == [{".gitignore", "pom.xml", PRICE, "src/test/java/shop/PriceTest.java"}]
    assert agent.environments[0]["GEMINI_MODEL"] == "gemini-test"
    # Everything needed to look into it later is kept, and the clone is not.
    assert "+class Price" in (results / "order-total-1.diff").read_text(encoding="utf-8")
    assert {path.name for path in results.iterdir()} == {
        "settings.json", "tries.jsonl",
        "order-total-1.json", "order-total-1.log", "order-total-1.diff",
    }  # fmt: skip
    assert not Path(done.report["folder"]).exists()
    [line] = (results / "tries.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["status"] == "solved"


def test_the_command_carries_every_setting(task):
    settings = Settings("m", "spring:test", max_steps=7, time_limit=9, context_budget=0)

    command = loopsmith_command(task, Path("repo"), Path("r.json"), settings)

    args = loopsmith.cli.build_parser().parse_args(
        [part if part != "r.json" else str(Path("r-new.json")) for part in command[3:]]
    )
    assert (args.max_steps, args.time_limit, args.command_timeout) == (7, 9, 180)
    assert (args.context_budget, args.sandbox_image, args.yes) == (0, "spring:test", True)


def test_an_issue_that_starts_with_a_dash_is_still_the_task(task):
    write(task.folder, {"issue.md": "--yes, orders fail\n"})

    command = loopsmith_command(task, Path("repo"), Path("r.json"), SETTINGS)

    assert loopsmith.cli.build_parser().parse_args(command[3:]).task == "--yes, orders fail"


def test_an_agent_that_only_talks_has_not_solved_it(task, expected, maven, results):
    agent = RealLoopsmith(["It looks fine to me."])

    [done] = run_benchmark([task], SETTINGS, results, maven, lambda text: None, agent)

    assert (done.status, done.reason) == ("failed", "changed nothing")


def test_work_done_before_the_steps_ran_out_is_scored(task, expected, maven, results):
    settings = Settings("m", "spring:test", tries=1, max_steps=2)

    [done] = run_benchmark(
        [task], settings, results, maven, lambda text: None, RealLoopsmith([[EDIT], [READ]])
    )

    assert done.report["outcome"] == "step_limit"
    assert done.status == "solved"


def test_an_overloaded_model_is_not_the_agents_failure(task, expected, maven, results):
    settings = Settings("m", "spring:test", tries=5)
    said = []

    tries = run_benchmark(
        [task], settings, results, maven, said.append, RealLoopsmith(Overloaded(), Overloaded())
    )

    # Two in a row are enough to know that a third would only cost more.
    assert [done.status for done in tries] == ["not counted", "not counted"]
    assert tries[0].reason == "High demand."
    assert said[-1] == "Stopped: 2 tries in a row could not be counted."


def test_loopsmith_dying_without_a_report_is_a_failure(task, expected, maven, results):
    [done] = run_benchmark(
        [task], SETTINGS, results, maven, lambda text: None, lambda *launch: None
    )

    assert done.status == "failed"
    assert "stopped without a report; see order-total-1.log" in done.reason
    assert done.report is None


def test_unchecked_tasks_stop_the_benchmark_before_it_costs_anything(task, maven, results):
    agent = RealLoopsmith()

    with pytest.raises(TaskError, match="has not been checked yet"):
        run_benchmark([task], SETTINGS, results, maven, lambda text: None, agent)

    assert agent.commands == []


def test_the_summary_counts_only_what_can_be_counted(task, expected, maven, results):
    settings = Settings("asked-for", "spring:test", tries=3)
    agent = RealLoopsmith(
        [
            ModelReply("", (EDIT,), usage=Usage(1_000, 50, 0), model="answered"),
            ModelReply("Fixed.", usage=Usage(3_000, 50, 500), model="answered"),
        ],
        Overloaded(),
        ["It looks fine to me."],
    )

    text = summary(run_benchmark([task], settings, results, maven, lambda text: None, agent), settings)

    assert "order-total" in text and "1 of 2" in text
    assert "solved 1 of 2 counted tries (50%)" in text
    assert "not counted, because the agent was not the cause: 1" in text
    assert "tokens: 4,000 in (500 of them cached), 100 out" in text
    assert "model asked for: asked-for; answered by: answered" in text


# --- The image ---


def test_the_image_is_built_once_on_loopsmiths_java_image():
    built: list[list[str]] = []

    def docker(args, timeout_seconds):
        if args[:3] == ["docker", "image", "inspect"]:
            return (0 if "java" in args[3] or built else 1), ""
        assert (Path(args[-1]) / "pom.xml").is_file()
        built.append(args)
        return 0, ""

    said = []
    tag = ensure_spring_image(said.append, docker)
    again = ensure_spring_image(said.append, docker)

    assert tag == again and tag.startswith("loopsmith-spring:")
    assert len(built) == len(said) == 1
    base = next(part for part in built[0] if part.startswith("BASE="))
    assert base.startswith("BASE=loopsmith-sandbox-java:")
    assert "benchmark" not in tag  # the agent is told this name


def test_a_changed_library_gives_a_new_image(tmp_path):
    copy_files(SPRING_FOLDER, tmp_path)
    before = spring_image_tag("java:1", tmp_path)

    assert before == spring_image_tag("java:1")  # the same files, the same tag
    assert before != spring_image_tag("java:2", tmp_path)
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    assert before != spring_image_tag("java:1", tmp_path)


# --- The command line ---


@pytest.fixture
def bench(task, maven, monkeypatch, tmp_path):
    """The command line, with the stand-ins in place of Docker."""
    monkeypatch.setattr(command_line, "load_tasks", lambda names: load_tasks(names, task.folder.parent))
    monkeypatch.setattr(command_line, "ensure_spring_image", lambda say: "spring:test")
    monkeypatch.setattr(command_line, "docker_sandbox", lambda image: maven)
    monkeypatch.setattr(command_line, "RESULTS_FOLDER", tmp_path / "results")
    return command_line.main


def test_check_says_which_tasks_are_right(bench, task, capsys):
    assert bench(["check"]) == 0

    out = capsys.readouterr().out
    assert "Tests that start passing with the fix: 1; that pass before and after: 2" in out
    assert "1 of 1 tasks are right" in out
    assert task.expected().starts_passing == ("shop.TotalTest.multiplies",)


def test_output_saved_to_a_file_can_hold_any_character(bench, task, monkeypatch):
    # As Windows gives it to `python -m benchmark check > log.txt`.
    file = io.BytesIO()
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(file, encoding="cp1252"))
    write(task.folder, {"fix/\u2713.txt": "not in src/main"})

    assert bench(["check"]) == 1

    sys.stdout.flush()
    assert "not \u2713.txt" in file.getvalue().decode("utf-8")


def test_check_goes_on_after_a_wrong_task(bench, task, capsys):
    write(task.folder.parent / "another", {"issue.md": "Broken.\n"})

    assert bench(["check"]) == 1

    out = capsys.readouterr().out
    assert "wrong: project/pom.xml is missing" in out
    assert "1 of 2 tasks are right" in out


def test_run_does_not_start_without_a_yes(bench, expected, tmp_path, capsys):
    assert bench(["run", "--model", "m"]) == 1  # pytest gives it no terminal

    assert "Not started: no terminal to ask on" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_run_needs_the_models_name(bench, capsys):
    with pytest.raises(SystemExit):
        bench(["run"])

    assert "--model" in capsys.readouterr().err


def test_an_unknown_task_is_an_error(bench, capsys):
    assert bench(["check", "no-such-task"]) == 1

    assert "Error: no task named no-such-task" in capsys.readouterr().err
