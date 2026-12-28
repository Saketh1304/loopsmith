"""Tests for --report: how a run went, as JSON for another program (decision 93).

The runs here work in the test's own folder. The parts that need a clone or
a pull request are tested with the other --repo tests, in test_docker.py.
"""

import json

import pytest

from loopsmith import cli
from loopsmith.cli import main
from loopsmith.config import MODEL_VAR, ConfigError
from loopsmith.llm import ModelError, ModelReply, ToolCall, Usage
from loopsmith.llm.fake import FakeClient
from loopsmith.report import RunRecord, error_kind, write_report
from loopsmith.repo import RepoError
from loopsmith.sandbox import SandboxError, SetupError


@pytest.fixture
def report(tmp_path, monkeypatch):
    """Where the report goes: a folder beside the project the run works in."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return tmp_path / "run.json"


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def look(usage: Usage | None = None, model: str | None = None) -> ModelReply:
    """The model asking to list the folder: one step that changes nothing."""
    return ModelReply(text="", tool_calls=(ToolCall("list_files", {}),), usage=usage, model=model)


class FailsAfter:
    """Gives the scripted replies, then raises `error`."""

    def __init__(self, error: BaseException, *replies: ModelReply):
        self._error = error
        self._replies = list(replies)

    def generate(self, messages, system=None, tools=None):
        if not self._replies:
            raise self._error
        return self._replies.pop(0)


def test_a_finished_run_is_reported(report, monkeypatch, clock, capsys):
    monkeypatch.setenv(MODEL_VAR, "asked-for")
    client = FakeClient(
        [
            look(Usage(100, 10, 0), model="answered"),
            ModelReply("All good.", usage=Usage(150, 20, 90), model="answered"),
        ],
        after_each=lambda: clock.advance(7.25),
    )

    exit_code = main(["Look around", "--report", str(report)], client=client, clock=clock)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == "All good.\n"  # stdout still holds only the answer
    assert f"wrote the report to {report}" in captured.err
    # The whole report, so a field cannot change its name or go missing
    # without this test saying so: other programs depend on them.
    assert read(report) == {
        "report_version": 1,
        "loopsmith_version": "0.1.0",
        "task": "Look around",
        "outcome": "finished",
        "exit_code": 0,
        "error": None,
        "answer": "All good.",
        "steps": 2,
        "seconds": 14.5,
        "model": "asked-for",
        "answered_by": ["answered"],
        "model_calls": 2,
        "tokens": {"input": 250, "cached": 90, "output": 30},
        "folder": None,
        "branch": None,
        "commit": None,
        "changed_files": [],
        "pull_request": None,
        "notes": [],
    }


def test_without_the_option_no_report_is_written(report, capsys):
    main(["hi"], client=FakeClient(["Hi."]))

    assert list(report.parent.iterdir()) == [report.parent / "project"]
    assert "report" not in capsys.readouterr().err


def test_running_out_of_steps_is_reported(report):
    main(["loop", "--max-steps", "2", "--report", str(report)], client=FakeClient([look()] * 2))

    found = read(report)
    assert (found["outcome"], found["exit_code"], found["steps"]) == ("step_limit", 1, 2)
    assert found["answer"] is None  # the stop message is not the agent's answer


def test_running_out_of_time_is_reported(report, clock):
    client = FakeClient([look()] * 3, after_each=lambda: clock.advance(40))

    main(["loop", "--time-limit", "1", "--report", str(report)], client=client, clock=clock)

    found = read(report)
    assert (found["outcome"], found["exit_code"], found["steps"]) == ("time_limit", 1, 2)


def test_a_model_error_is_reported_with_what_the_run_had_used(report):
    # The agent never returns a result here, so its own totals are lost. The
    # cost is still known, because it is counted call by call.
    client = FailsAfter(ModelError("Overloaded.", status=503), look(Usage(100, 10, 0)))

    main(["Look", "--report", str(report)], client=client)

    found = read(report)
    assert (found["outcome"], found["exit_code"]) == ("error", 1)
    assert found["error"] == {"kind": "model", "message": "Overloaded."}
    assert found["steps"] is None
    assert found["model_calls"] == 1
    assert found["tokens"] == {"input": 100, "cached": 0, "output": 10}
    assert found["notes"] == ["The run stopped with an error: Overloaded."]


def test_a_sub_agents_calls_are_counted(report):
    client = FakeClient(
        [
            ModelReply("", (ToolCall("delegate", {"task": "Look."}),), usage=Usage(100, 10, 0)),
            ModelReply("Found it.", usage=Usage(30, 3, 0)),  # the sub-agent
            ModelReply("Done.", usage=Usage(120, 12, 0)),
        ]
    )

    main(["Look", "--report", str(report)], client=client)

    found = read(report)
    assert found["model_calls"] == 3
    assert found["tokens"] == {"input": 250, "cached": 0, "output": 25}
    assert found["steps"] == 2  # the main agent's own


def test_ctrl_c_is_reported(report):
    exit_code = main(["Look", "--report", str(report)], client=FailsAfter(KeyboardInterrupt()))

    found = read(report)
    assert exit_code == 130
    assert (found["outcome"], found["exit_code"]) == ("interrupted", 130)


def test_a_missing_key_is_reported(report):
    exit_code = main(["Look", "--report", str(report)])  # the real client needs a key

    found = read(report)
    assert exit_code == 1
    assert found["error"]["kind"] == "config"
    assert found["model_calls"] == 0


def test_a_bug_in_loopsmith_is_reported_and_still_raised(report):
    with pytest.raises(ZeroDivisionError):
        main(["Look", "--report", str(report)], client=FailsAfter(ZeroDivisionError("oops")))

    found = read(report)
    assert (found["outcome"], found["exit_code"]) == ("error", 1)
    assert found["error"] == {"kind": "unexpected", "message": "oops"}


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (ConfigError("x"), "config"),
        (ModelError("x"), "model"),
        (SetupError("x"), "setup"),  # a SandboxError too: the closer name wins
        (SandboxError("x"), "sandbox"),
        (RepoError("x"), "repository"),
        (OSError("x"), "unexpected"),
    ],
)
def test_each_error_has_a_kind(error, kind):
    assert error_kind(error) == kind


# --- The file ---


def test_an_existing_file_is_never_replaced(report, capsys):
    report.write_text("my notes", encoding="utf-8")
    client = FakeClient(["never used"])

    with pytest.raises(SystemExit) as exit_info:
        main(["hi", "--report", str(report)], client=client)

    assert exit_info.value.code == 2
    assert "already exists; name a new file" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == "my notes"
    assert client.calls == []


def test_the_reports_folder_must_exist(report, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["hi", "--report", str(report.parent / "no" / "run.json")], client=FakeClient([]))

    assert exit_info.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_report_needs_a_task(report, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--list-models", "--report", str(report)], client=FakeClient([]))

    assert exit_info.value.code == 2
    assert "--report needs a task" in capsys.readouterr().err


def test_a_report_that_cannot_be_written_fails_the_run(report, monkeypatch, capsys):
    def disk_full(path, data):
        raise OSError("No space left on device")

    monkeypatch.setattr(cli, "write_report", disk_full)

    exit_code = main(["hi", "--report", str(report)], client=FakeClient(["Hi."]))

    captured = capsys.readouterr()
    assert exit_code == 1  # a program waiting for the file must not read success
    assert captured.out == "Hi.\n"
    assert f"could not write the report to {report} (No space left on device)" in captured.err


def test_the_file_is_plain_ascii_and_nothing_else_is_left(tmp_path):
    # \ud800 is half of a character: text a model could send, and one that
    # cannot be written as UTF-8.
    write_report(tmp_path / "run.json", RunRecord("Fix caf\u00e9 \ud800").to_json(0, 1.0))

    assert (tmp_path / "run.json").read_bytes().isascii()
    assert read(tmp_path / "run.json")["task"] == "Fix caf\u00e9 \ud800"
    assert [path.name for path in tmp_path.iterdir()] == ["run.json"]
