"""Tests for the Docker executor and the --sandbox flag, without Docker.

A fake stands in for the `docker` program: it records every command
loopsmith would run and answers with scripted results. The real thing is
tested in test_docker_live.py, which only runs when asked to.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import loopsmith.cli
import loopsmith.repo
from loopsmith.cli import main, short_list, system_prompt
from loopsmith.config import API_KEY_VAR, GITHUB_TOKEN_VAR
from loopsmith.github import GitHubError
from loopsmith.repo import RepoError
from loopsmith.llm import ModelError, ModelReply, ToolCall
from loopsmith.llm.fake import FakeClient
from loopsmith.sandbox import (
    IMAGE_DESCRIPTION,
    CommandResult,
    CommandTimedOut,
    DockerExecutor,
    SandboxError,
    current_user,
)
from loopsmith.sandbox.image import JAVA_IMAGE, PYTHON_IMAGE
from loopsmith.sandbox.docker import (
    LABEL,
    MEMORY_LIMIT,
    PIDS_LIMIT,
    TMP_MOUNT,
    cpu_limit,
)
from loopsmith.tools import Workspace
from loopsmith.tools.shell import run_command_tool


class FakeDocker:
    """Stands in for the `docker` program. Called with the command's words
    and a time limit, as the real ProcessRunner is."""

    def __init__(
        self,
        start_result=(0, "3f9a1c\n"),
        exec_result=(0, ""),
        exec_times_out=False,
        start_times_out=False,
        missing=False,
        setup_result=(0, "installed\n"),
        setup_times_out=False,
    ):
        self.start_result = start_result
        self.exec_result = exec_result
        self.exec_times_out = exec_times_out
        self.start_times_out = start_times_out
        self.missing = missing
        self.setup_result = setup_result
        self.setup_times_out = setup_times_out
        self.calls: list[tuple[list[str], int | None]] = []

    def __call__(self, args, timeout_seconds):
        self.calls.append((args, timeout_seconds))
        if self.missing:
            raise FileNotFoundError("docker")
        subcommand = args[1]
        if subcommand == "run":
            if args[-3:-1] == ["sh", "-c"]:  # a setup container
                if self.setup_times_out:
                    raise subprocess.TimeoutExpired(args, timeout_seconds)
                return self.setup_result
            if "--detach" not in args:  # a helper, like the one opening the home folder
                return 0, ""
            if self.start_times_out:
                raise subprocess.TimeoutExpired(args, timeout_seconds)
            return self.start_result
        if subcommand == "exec":
            if self.exec_times_out:
                raise subprocess.TimeoutExpired(args, timeout_seconds)
            return self.exec_result
        return 0, ""

    def subcommands(self) -> list[str]:
        return [args[1] for args, _ in self.calls]

    def last(self, subcommand: str) -> list[str]:
        return [args for args, _ in self.calls if args[1] == subcommand][-1]

    def setup_call(self) -> list[str]:
        return [args for args, _ in self.calls if args[-3:-1] == ["sh", "-c"]][-1]

    def volume_calls(self) -> list[list[str]]:
        return [args for args, _ in self.calls if args[1] == "volume"]


# Any image name will do for these tests: the fake runs nothing.
STAND_IN_IMAGE = "python:3.12-slim"


def executor(tmp_path, docker: FakeDocker, **options) -> DockerExecutor:
    options.setdefault("image", STAND_IN_IMAGE)
    return DockerExecutor(tmp_path, run_process=docker, **options)


# --- Starting the container ---


def test_start_runs_a_long_lived_container_with_the_project_mounted(tmp_path):
    docker = FakeDocker()

    box = executor(tmp_path, docker)
    box.start()

    args = docker.last("run")
    assert args[:2] == ["docker", "run"]
    for flag in ("--detach", "--init"):
        assert flag in args
    assert args[args.index("--label") + 1] == LABEL
    assert args[args.index("--volume") + 1] == f"{tmp_path}:/workspace"
    assert args[args.index("--workdir") + 1] == "/workspace"
    # The container just waits; commands arrive later with docker exec.
    assert args[-3:] == [STAND_IN_IMAGE, "sleep", "infinity"]
    assert box.container is not None
    assert box.container.startswith("loopsmith-")
    assert args[args.index("--name") + 1] == box.container


def test_the_image_can_be_chosen(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker, image="python:3.13-slim").start()

    assert docker.last("run")[-3] == "python:3.13-slim"


def test_the_container_runs_as_the_given_user(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker, user="1000:1000").start()

    args = docker.last("run")
    assert args[args.index("--user") + 1] == "1000:1000"


def test_without_a_user_docker_picks_its_own(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    assert "--user" not in docker.last("run")


def test_current_user_is_uid_and_gid_where_the_system_has_them(monkeypatch):
    monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(os, "getgid", lambda: 100, raising=False)
    assert current_user() == "1000:100"

    monkeypatch.delattr(os, "getuid")
    assert current_user() is None  # as on Windows


def test_the_api_key_is_never_given_to_the_container(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_VAR, "super-secret")
    docker = FakeDocker()

    box = executor(tmp_path, docker)
    box.start()
    box.run("env", 30)

    everything_sent = " ".join(" ".join(args) for args, _ in docker.calls)
    assert "super-secret" not in everything_sent
    assert API_KEY_VAR not in everything_sent


# --- Network, limits and hardening ---


def option(args: list[str], flag: str) -> str:
    """The value given after a flag, as in `--memory 2g`."""
    return args[args.index(flag) + 1]


def test_the_container_has_no_network_by_default(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    assert option(docker.last("run"), "--network") == "none"


def test_the_network_can_be_allowed(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker, network=True).start()

    assert "--network" not in docker.last("run")


def test_memory_cpu_and_process_limits_are_set(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    args = docker.last("run")
    assert option(args, "--memory") == MEMORY_LIMIT == "2g"
    # The same figure for memory-swap means no swap on top of the limit.
    assert option(args, "--memory-swap") == MEMORY_LIMIT
    assert option(args, "--cpus") == str(cpu_limit())
    assert option(args, "--pids-limit") == str(PIDS_LIMIT) == "512"


def test_the_cpu_limit_never_asks_for_more_cpus_than_the_machine_has(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert cpu_limit() == 2

    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert cpu_limit() == 1

    # cpu_count() can return None when Python cannot tell.
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert cpu_limit() == 1


def test_the_container_has_no_special_powers_and_read_only_system_files(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    args = docker.last("run")
    assert option(args, "--cap-drop") == "ALL"
    assert option(args, "--security-opt") == "no-new-privileges"
    assert "--read-only" in args
    # /tmp stays writable, limited in size, and programs in it can run.
    assert option(args, "--tmpfs") == TMP_MOUNT
    assert TMP_MOUNT.startswith("/tmp:rw,exec,")
    assert "size=512m" in TMP_MOUNT


def test_where_tells_the_model_there_is_no_network_and_what_is_writable(tmp_path):
    where = executor(tmp_path, FakeDocker()).where

    assert "no network access" in where
    assert "at most 2 GB of memory" in where
    assert "only the project folder and /tmp can be written to" in where


def test_where_says_so_when_the_network_is_allowed(tmp_path):
    where = executor(tmp_path, FakeDocker(), network=True).where

    assert "It has network access" in where


def test_the_system_prompt_carries_the_sandbox_rules(tmp_path):
    prompt = system_prompt(executor(tmp_path, FakeDocker()))

    assert "Commands run inside a Linux container" in prompt
    assert "no network access" in prompt


def test_a_command_killed_with_exit_code_137_is_explained(tmp_path):
    docker = FakeDocker(exec_result=(137, "building...\n"))

    result = executor(tmp_path, docker).run("make", 30)

    assert result.exit_code == 137
    assert result.output == (
        "building...\n\n[The command was killed (exit code 137), most likely for "
        "using more than the sandbox's 2 GB of memory.]"
    )


def test_the_explanation_survives_when_long_output_is_shortened(tmp_path):
    docker = FakeDocker(exec_result=(137, "x" * 50_000))
    tool = run_command_tool(Workspace(tmp_path), executor=executor(tmp_path, docker))

    result = tool.run({"command": "make"})

    assert result.startswith("exit code: 137\n")
    assert result.endswith("of memory.]")


# --- The project's history and secrets ---


def mounts(args: list[str]) -> list[str]:
    """Every `--volume` value, as in `C:\\proj:/workspace`."""
    return [args[i + 1] for i, word in enumerate(args) if word == "--volume"]


def hidden_mounts(args: list[str]) -> list[tuple[Path, str]]:
    """(file on this machine, path in the container) for each hidden secret.
    Split from the right, because a Windows path has a colon of its own."""
    found = []
    for mount in mounts(args):
        source, target, mode = mount.rsplit(":", 2) if mount.endswith(":ro") else (None, None, None)
        if target is not None and not target.endswith("/.git"):
            found.append((Path(source), target))
    return found


def make_secrets(root: Path) -> None:
    (root / ".env").write_text("GEMINI_API_KEY=real-looking\n", encoding="utf-8")
    (root / "backend").mkdir()
    (root / "backend" / ".env.local").write_text("DB_PASSWORD=x\n", encoding="utf-8")
    (root / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")


def test_the_git_history_is_mounted_read_only(tmp_path):
    (tmp_path / ".git").mkdir()
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    assert f"{tmp_path / '.git'}:/workspace/.git:ro" in mounts(docker.last("run"))


def test_the_history_can_come_from_another_folder(tmp_path):
    # A working copy has no .git of its own; the project's is shown instead.
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    copy_root = tmp_path / "copy"
    copy_root.mkdir()
    docker = FakeDocker()

    executor(copy_root, docker, git_dir=project / ".git").start()

    assert mounts(docker.last("run")) == [
        f"{copy_root}:/workspace",
        f"{project / '.git'}:/workspace/.git:ro",
    ]


def test_a_project_without_secrets_or_git_mounts_only_the_folder(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    assert mounts(docker.last("run")) == [f"{tmp_path}:/workspace"]


def test_secret_files_are_covered_by_an_empty_read_only_file(tmp_path):
    make_secrets(tmp_path)
    docker = FakeDocker()
    box = executor(tmp_path, docker)

    box.start()

    hidden = hidden_mounts(docker.last("run"))
    # Every secrets file, but not the key-free template.
    assert [target for _, target in hidden] == ["/workspace/.env", "/workspace/backend/.env.local"]
    [empty] = {source for source, _ in hidden}
    assert empty.exists()
    assert empty.stat().st_size == 0
    # The real files on this machine are untouched.
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "GEMINI_API_KEY=real-looking\n"

    box.stop()

    assert not empty.exists()


def test_the_hidden_file_path_has_one_spelling(tmp_path, monkeypatch):
    # A Windows short name such as RUNNER~1 may not work as a Docker mount
    # source. "x/.." stands in for such a second spelling of one folder.
    real_mkstemp = tempfile.mkstemp
    temp = tmp_path / "temp"
    (temp / "x").mkdir(parents=True)

    def roundabout_mkstemp(prefix=""):
        handle, name = real_mkstemp(prefix=prefix, dir=temp)
        return handle, str(temp / "x" / ".." / Path(name).name)

    monkeypatch.setattr(tempfile, "mkstemp", roundabout_mkstemp)
    project = tmp_path / "project"
    project.mkdir()
    make_secrets(project)
    docker = FakeDocker()
    box = executor(project, docker)

    box.start()

    [(source, _), *_] = hidden_mounts(docker.last("run"))
    assert ".." not in source.parts
    assert source == source.resolve()
    box.stop()


def test_a_failed_start_leaves_no_empty_file_behind(tmp_path):
    make_secrets(tmp_path)
    docker = FakeDocker(start_result=(1, "Cannot connect to the Docker daemon.\n"))

    with pytest.raises(SandboxError):
        executor(tmp_path, docker).start()

    [(empty, _), *_] = hidden_mounts(docker.last("run"))
    assert not empty.exists()


def test_a_replaced_container_hides_the_secrets_too(tmp_path):
    make_secrets(tmp_path)
    docker = FakeDocker(exec_times_out=True)
    box = executor(tmp_path, docker)
    box.start()
    first = docker.last("run")

    with pytest.raises(CommandTimedOut):
        box.run("sleep 100", 5)

    second = docker.last("run")
    assert second is not first
    assert [t for _, t in hidden_mounts(second)] == [t for _, t in hidden_mounts(first)]
    assert not hidden_mounts(first)[0][0].exists()  # the old empty file is gone
    assert hidden_mounts(second)[0][0].exists()
    box.stop()


def test_where_tells_the_model_about_git_and_env_files(tmp_path):
    (tmp_path / ".git").mkdir()

    where = executor(tmp_path, FakeDocker()).where

    assert "The .git folder is read-only, and .env files look empty" in where


def test_where_says_there_is_no_git_history_when_none_is_mounted(tmp_path):
    # As in a subfolder of a repository (examples/buggy_stats): the history
    # is further up, outside what the container sees. A live run spent a
    # step on `git diff` because the prompt said there was a .git folder.
    docker = FakeDocker()
    box = executor(tmp_path, docker)

    box.start()

    assert not any(m.endswith("/.git:ro") for m in mounts(docker.last("run")))
    assert "There is no git history, so git commands such as git diff fail" in box.where
    assert "The .git folder" not in box.where
    assert ".env files look empty" in box.where
    box.stop()


def test_where_follows_the_history_shown_not_the_folder(tmp_path):
    # A working copy has no .git of its own, but the project's is mounted.
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    copy_root = tmp_path / "copy"
    copy_root.mkdir()

    where = executor(copy_root, FakeDocker(), git_dir=project / ".git").where

    assert "The .git folder is read-only" in where
    assert "no git history" not in where


# --- When Docker cannot start it ---


def test_missing_docker_is_a_clear_sandbox_error(tmp_path):
    with pytest.raises(SandboxError, match="Docker is not installed"):
        executor(tmp_path, FakeDocker(missing=True)).start()


def test_a_docker_that_is_not_running_is_a_clear_sandbox_error(tmp_path):
    docker = FakeDocker(start_result=(1, "Cannot connect to the Docker daemon.\n"))

    with pytest.raises(SandboxError) as error_info:
        executor(tmp_path, docker).start()

    message = str(error_info.value)
    assert "Check that Docker Desktop is running" in message
    assert "Cannot connect to the Docker daemon." in message


def test_a_start_that_takes_too_long_is_a_sandbox_error(tmp_path):
    with pytest.raises(SandboxError, match="did not start the container"):
        executor(tmp_path, FakeDocker(start_times_out=True)).start()


# --- Running commands ---


def test_a_command_runs_in_the_container_through_sh(tmp_path):
    docker = FakeDocker(exec_result=(1, "1 failed\n"))
    box = executor(tmp_path, docker)
    box.start()

    result = box.run("pytest -q", 30)

    assert docker.calls[-1] == (
        ["docker", "exec", "--workdir", "/workspace", box.container, "sh", "-c", "pytest -q"],
        30,
    )
    assert result == CommandResult(1, "1 failed\n")


def test_the_first_command_starts_the_container_if_needed(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).run("ls", 30)

    assert docker.subcommands() == ["run", "exec"]


def test_a_timeout_replaces_the_container_so_nothing_keeps_running(tmp_path):
    docker = FakeDocker(exec_times_out=True)
    box = executor(tmp_path, docker)
    box.start()
    old = box.container

    with pytest.raises(CommandTimedOut):
        box.run("sleep 100", 5)

    # The old container, with the stuck command in it, is removed, and a
    # fresh one is ready for the next command.
    assert docker.subcommands() == ["run", "exec", "rm", "run"]
    assert docker.last("rm") == ["docker", "rm", "--force", old]
    assert box.container is not None
    assert box.container != old


def test_run_command_works_through_the_docker_executor(tmp_path):
    docker = FakeDocker(exec_result=(0, "hello\n"))
    tool = run_command_tool(Workspace(tmp_path), executor=executor(tmp_path, docker))

    assert tool.run({"command": "echo hello"}) == "exit code: 0\nhello"


def test_where_tells_the_model_it_is_a_linux_container(tmp_path):
    where = executor(tmp_path, FakeDocker()).where

    assert "Linux container" in where
    assert STAND_IN_IMAGE in where


def test_where_says_what_is_in_the_image_when_told(tmp_path):
    box = executor(
        tmp_path, FakeDocker(), image="loopsmith-sandbox:abc", image_description=IMAGE_DESCRIPTION
    )

    assert "(Docker image loopsmith-sandbox:abc: Python 3.12 with pytest and git)" in box.where


# --- Stopping ---


def test_stop_removes_the_container_once(tmp_path):
    docker = FakeDocker()
    box = executor(tmp_path, docker)
    box.start()
    name = box.container

    box.stop()
    box.stop()

    assert docker.subcommands() == ["run", "rm"]
    assert docker.last("rm") == ["docker", "rm", "--force", name]
    assert box.container is None


def test_stop_never_raises(tmp_path):
    def docker(args, timeout_seconds):
        if args[1] == "rm":
            raise OSError("Docker went away")
        return 0, ""

    box = executor(tmp_path, docker)
    box.start()

    box.stop()  # no exception

    assert box.container is None


def test_a_with_block_starts_and_always_stops(tmp_path):
    docker = FakeDocker()

    with pytest.raises(RuntimeError):
        with executor(tmp_path, docker) as box:
            assert box.container is not None
            raise RuntimeError("something failed during the run")

    assert docker.subcommands() == ["run", "rm"]


# --- Setup and the home volume (decisions 82 and 83) ---


def test_setup_runs_in_a_container_of_its_own_with_the_network_on(tmp_path):
    docker = FakeDocker()

    result = executor(tmp_path, docker, keep_home=True).run_setup("pip install -e .", 600)

    setup = docker.setup_call()
    assert result == CommandResult(0, "installed\n")
    assert setup[:3] == ["docker", "run", "--rm"]  # removed when the command ends
    assert setup[-4:] == [STAND_IN_IMAGE, "sh", "-c", "pip install -e ."]
    assert setup[setup.index("--name") + 1].startswith("loopsmith-setup-")
    assert "--network" not in setup  # Docker's default network
    # Otherwise the same box as the agent's: folders, limits, hardening.
    assert setup[setup.index("--volume") + 1] == f"{tmp_path}:/workspace"
    for flag in ("--init", "--read-only", "--cap-drop", "--memory", "--pids-limit", "--tmpfs"):
        assert flag in setup


def test_setup_and_the_agents_container_share_a_home_volume(tmp_path):
    docker = FakeDocker()
    box = executor(tmp_path, docker, keep_home=True)

    box.run_setup("pip install -e .", 600)
    box.start()

    volume = box.home_volume
    assert volume.startswith("loopsmith-home-")
    assert docker.volume_calls() == [["docker", "volume", "create", "--label", LABEL, volume]]
    agent = docker.last("run")
    for args in (docker.setup_call(), agent):
        assert f"{volume}:/home/loopsmith" in args
        assert "HOME=/home/loopsmith" in args
    assert agent[agent.index("--network") + 1] == "none"  # the agent still has none


def test_without_setup_the_home_folder_stays_in_tmp(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker).start()

    assert "HOME=/tmp" in docker.last("run")
    assert docker.volume_calls() == []


def test_root_opens_the_home_volume_to_a_non_root_user(tmp_path):
    # A new volume belongs to root; the container's user could not write
    # to it (seen on 2026-12-12). No special powers are needed for this.
    docker = FakeDocker()

    executor(tmp_path, docker, keep_home=True, user="1000:1000").start()

    [opener] = [args for args, _ in docker.calls if args[-3:] == ["chmod", "1777", "/home/loopsmith"]]
    assert opener[opener.index("--user") + 1] == "0:0"
    assert opener[opener.index("--cap-drop") + 1] == "ALL"
    assert opener[opener.index("--network") + 1] == "none"


def test_running_as_root_needs_no_opening(tmp_path):
    docker = FakeDocker()

    executor(tmp_path, docker, keep_home=True).start()

    assert not any("chmod" in args for args, _ in docker.calls)


def test_a_replaced_container_keeps_the_home_volume(tmp_path):
    docker = FakeDocker(exec_times_out=True)
    box = executor(tmp_path, docker, keep_home=True)
    box.start()
    volume = box.home_volume

    with pytest.raises(CommandTimedOut):
        box.run("sleep 1000", 5)

    assert box.home_volume == volume
    assert len(docker.volume_calls()) == 1  # made once, never removed
    assert f"{volume}:/home/loopsmith" in docker.last("run")


def test_stop_removes_the_home_volume_once(tmp_path):
    docker = FakeDocker()
    box = executor(tmp_path, docker, keep_home=True)
    box.start()
    volume = box.home_volume

    box.stop()
    box.stop()

    assert docker.volume_calls()[1:] == [["docker", "volume", "rm", "--force", volume]]
    assert box.home_volume is None


def test_a_setup_that_runs_too_long_is_removed(tmp_path):
    docker = FakeDocker(setup_times_out=True)
    box = executor(tmp_path, docker, keep_home=True)

    with pytest.raises(CommandTimedOut):
        box.run_setup("sleep 1000", 10)

    setup = docker.setup_call()
    assert docker.last("rm") == ["docker", "rm", "--force", setup[setup.index("--name") + 1]]
    assert box.setup_command is None


def test_setup_without_docker_is_a_clear_sandbox_error(tmp_path):
    with pytest.raises(SandboxError, match="Docker is not installed"):
        executor(tmp_path, FakeDocker(missing=True), keep_home=True).run_setup("true", 10)


def test_where_says_that_setup_ran_and_the_home_folder_can_be_written(tmp_path):
    box = executor(tmp_path, FakeDocker(), keep_home=True)
    assert "setup command" not in box.where

    box.run_setup("pip install -e .", 600)

    assert "the project folder, /tmp and the home folder (/home/loopsmith)" in box.where
    assert "the setup command `pip install -e .` ran here with the network on" in box.where


# --- The --sandbox flag ---


class FakeSandbox:
    """Replaces DockerExecutor inside the CLI for these tests."""

    where = "inside a fake container"
    made: list["FakeSandbox"] = []
    fail_to_start = False
    # What the fake setup does: its result, whether it runs out of time, and
    # the files it writes into the work folder, as `pip install -e .`
    # writes a *.egg-info folder.
    setup_result = CommandResult(0, "set up")
    setup_times_out = False
    files_setup_makes: dict[str, bytes] = {}

    def __init__(
        self,
        root,
        image,
        user=None,
        network=False,
        image_description=None,
        git_dir=None,
        keep_home=False,
    ):
        self.root = root
        self.git_dir = git_dir
        self.image = image
        self.image_description = image_description
        self.network = network
        self.keep_home = keep_home
        self.started = False
        self.stopped = False
        self.commands: list[str] = []
        self.timeouts: list[int] = []  # each command's time limit
        self.setup_commands: list[str] = []
        self.setup_timeouts: list[int] = []
        FakeSandbox.made.append(self)

    def run_setup(self, command, timeout_seconds):
        self.setup_commands.append(command)
        self.setup_timeouts.append(timeout_seconds)
        for relative, content in FakeSandbox.files_setup_makes.items():
            path = Path(self.root) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if FakeSandbox.setup_times_out:
            raise CommandTimedOut()
        return FakeSandbox.setup_result

    def start(self):
        if FakeSandbox.fail_to_start:
            raise SandboxError("Docker could not start the sandbox container.")
        self.started = True

    def stop(self):
        self.stopped = True

    def run(self, command, timeout_seconds):
        self.commands.append(command)
        self.timeouts.append(timeout_seconds)
        return CommandResult(0, "ran in the box")


LOOPSMITH_IMAGE = "loopsmith-sandbox:fake"


class FakeImageBuilder:
    """Replaces ensure_image inside the CLI: no Docker, no build."""

    def __init__(self):
        self.calls = 0
        self.asked_for: list[str] = []  # which of loopsmith's images, by name
        self.needs_build = False  # when True, it reports a first-time build
        self.error: SandboxError | None = None

    def __call__(self, on_build=None, image=PYTHON_IMAGE):
        self.calls += 1
        self.asked_for.append(image.name)
        if self.error is not None:
            raise self.error
        tag = LOOPSMITH_IMAGE if image is PYTHON_IMAGE else f"{image.repository}:fake"
        if self.needs_build and on_build is not None:
            on_build(tag)
        return tag


@pytest.fixture
def fake_sandbox(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loopsmith.cli, "DockerExecutor", FakeSandbox)
    monkeypatch.setattr(FakeSandbox, "made", [])
    monkeypatch.setattr(FakeSandbox, "fail_to_start", False)
    monkeypatch.setattr(FakeSandbox, "setup_result", CommandResult(0, "set up"))
    monkeypatch.setattr(FakeSandbox, "setup_times_out", False)
    monkeypatch.setattr(FakeSandbox, "files_setup_makes", {})
    FakeSandbox.images = FakeImageBuilder()
    monkeypatch.setattr(loopsmith.cli, "ensure_image", FakeSandbox.images)
    return FakeSandbox


def test_sandbox_flag_runs_commands_in_the_container(fake_sandbox, capsys):
    client = FakeClient([ToolCall("run_command", {"command": "pytest"}), "Done."])

    exit_code = main(["run the tests", "--sandbox", "--yes"], client=client)

    assert exit_code == 0
    [box] = fake_sandbox.made
    # loopsmith's own image, and the model is told what is in it.
    assert box.image == LOOPSMITH_IMAGE
    assert box.image_description == IMAGE_DESCRIPTION
    assert box.network is False
    assert box.commands == ["pytest"]
    assert (box.started, box.stopped) == (True, True)
    # The model is told where its commands run, and saw the box's output.
    history, system, _ = client.calls[-1]
    assert "Commands run inside a fake container." in system
    assert history[-1].tool_results[0].content == "exit code: 0\nran in the box"
    assert (
        f"starting the sandbox container ({LOOPSMITH_IMAGE}, no network)"
        in capsys.readouterr().err
    )


def test_a_command_gets_sixty_seconds_or_what_command_timeout_says(fake_sandbox):
    # Decision 95: a Spring Boot project's tests can need more than a minute.
    def run(*flags: str) -> tuple[int, str]:
        client = FakeClient([ToolCall("run_command", {"command": "mvn test"}), "Done."])
        main(["test it", "--sandbox", "--yes", *flags], client=client)
        [tool] = [tool for tool in client.calls[0][2] if tool.name == "run_command"]
        return fake_sandbox.made[-1].timeouts[0], tool.description

    limit, description = run()
    assert limit == 60
    assert "stopped after 60 seconds" in description

    limit, description = run("--command-timeout", "180")
    assert limit == 180
    assert "stopped after 180 seconds" in description  # the model is told too


def test_the_time_limit_still_cuts_a_long_command_timeout(fake_sandbox, clock):
    client = FakeClient([ToolCall("run_command", {"command": "mvn test"}), "Done."])

    main(
        ["test it", "--sandbox", "--yes", "--command-timeout", "180", "--time-limit", "2"],
        client=client,
        clock=clock,
    )

    assert fake_sandbox.made[0].timeouts == [120]


def test_the_first_run_builds_the_image_and_says_so(fake_sandbox, capsys):
    fake_sandbox.images.needs_build = True

    main(["hi", "--sandbox"], client=FakeClient(["Hi."]))

    err = capsys.readouterr().err
    assert f"building the sandbox image {LOOPSMITH_IMAGE}: first time only" in err
    # Built before the container starts, which is what uses it.
    assert err.index("building the sandbox image") < err.index("starting the sandbox container")


def test_an_image_that_cannot_be_built_stops_the_run_before_any_model_call(
    fake_sandbox, capsys
):
    fake_sandbox.images.error = SandboxError("Docker could not build the sandbox image.")
    client = FakeClient(["never used"])

    exit_code = main(["hi", "--sandbox"], client=client)

    assert exit_code == 1
    assert "Error: Docker could not build the sandbox image." in capsys.readouterr().err
    assert fake_sandbox.made == []
    assert client.calls == []


def test_the_sandbox_network_flag_reaches_the_container(fake_sandbox, capsys):
    main(["hi", "--sandbox", "--sandbox-network"], client=FakeClient(["Hi."]))

    assert fake_sandbox.made[0].network is True
    assert "with network)" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [["--sandbox-network"], ["--sandbox-image", "python:3.13-slim"], ["--setup", "pip install ."]],
)
def test_sandbox_options_without_the_sandbox_are_refused(fake_sandbox, capsys, flags):
    # Ignoring them would let someone believe commands are sandboxed.
    client = FakeClient(["never used"])

    with pytest.raises(SystemExit) as exit_info:
        main(["hi", *flags], client=client)

    assert exit_info.value.code == 2
    assert "only work with --sandbox" in capsys.readouterr().err
    assert fake_sandbox.made == []
    assert client.calls == []


def test_the_sandbox_image_can_be_chosen_on_the_command_line(fake_sandbox):
    main(["hi", "--sandbox", "--sandbox-image", "python:3.13-slim"], client=FakeClient(["Hi."]))

    box = fake_sandbox.made[0]
    assert box.image == "python:3.13-slim"
    # Someone else's image: nothing to build, and nothing to tell the model
    # about what is inside it.
    assert fake_sandbox.images.calls == 0
    assert box.image_description is None


def test_java_names_loopsmiths_own_java_image(fake_sandbox, capsys):
    # Decision 85: asked for by name, built on first use like the default.
    fake_sandbox.images.needs_build = True

    main(["hi", "--sandbox", "--sandbox-image", "java"], client=FakeClient(["Hi."]))

    box = fake_sandbox.made[0]
    assert fake_sandbox.images.asked_for == ["java"]
    assert box.image == "loopsmith-sandbox-java:fake"
    assert box.image_description == JAVA_IMAGE.description
    assert "building the sandbox image loopsmith-sandbox-java:fake" in capsys.readouterr().err


def test_python_names_loopsmiths_own_python_image(fake_sandbox):
    main(["hi", "--sandbox", "--sandbox-image", "python"], client=FakeClient(["Hi."]))

    assert fake_sandbox.images.asked_for == ["python"]
    assert fake_sandbox.made[0].image == LOOPSMITH_IMAGE


# --- The agent works on a copy (decision 68) ---


class ReviewAnswer:
    """Stands in for the question at the end: records the review shown and
    gives a scripted answer."""

    def __init__(self, answer: bool):
        self.answer = answer
        self.reviews: list[str] = []

    def __call__(self, review: str) -> bool:
        self.reviews.append(review)
        return self.answer


EDIT_STATS = ToolCall("write_file", {"path": "stats.py", "content": "fixed\n"})


def run_sandboxed(tmp_path, answer: bool, client=None):
    (tmp_path / "stats.py").write_bytes(b"buggy\n")
    confirm = ReviewAnswer(answer)
    exit_code = main(
        ["fix the bug", "--sandbox", "--yes"],
        client=client or FakeClient([EDIT_STATS, "Done."]),
        confirm_apply=confirm,
    )
    return exit_code, confirm


def test_a_kept_copy_stays_out_of_the_real_temporary_folder(fake_sandbox, tmp_path):
    # Answering no keeps the copy, as in a real run. In a test it must land
    # in the test's own temporary folder (conftest.py), and never inside
    # the project it copies.
    run_sandboxed(tmp_path, answer=False)

    [box] = fake_sandbox.made
    assert box.root.is_relative_to(Path(tempfile.gettempdir()).resolve())
    assert not box.root.is_relative_to(tmp_path.resolve())


def test_the_work_so_far_is_still_offered_after_the_time_limit(fake_sandbox, tmp_path, clock):
    # The edit is made, then time runs out before the agent finishes. As at
    # the step limit, the change is shown for review (decision 75).
    (tmp_path / "stats.py").write_bytes(b"buggy\n")
    confirm = ReviewAnswer(False)
    client = FakeClient(
        [EDIT_STATS, ToolCall("list_files", {}), "Done."],
        after_each=lambda: clock.advance(40),
    )

    exit_code = main(
        ["fix the bug", "--sandbox", "--yes", "--time-limit", "1"],
        client=client,
        confirm_apply=confirm,
        clock=clock,
    )

    assert exit_code == 1
    [review] = confirm.reviews
    assert "stats.py" in review
    assert fake_sandbox.made[0].stopped


def test_the_agent_and_the_container_work_on_a_copy(fake_sandbox, tmp_path, capsys):
    exit_code, confirm = run_sandboxed(tmp_path, answer=False)

    assert exit_code == 0
    [box] = fake_sandbox.made
    # The container got the copy, and the project's own history.
    assert box.root != tmp_path
    assert box.git_dir == tmp_path / ".git"
    # The agent's edit is in the copy; the project is untouched.
    assert (tmp_path / "stats.py").read_bytes() == b"buggy\n"
    assert (box.root / "stats.py").read_bytes() == b"fixed\n"
    err = capsys.readouterr().err
    assert "working on a copy of the project (1 files)" in err
    assert f"not applied. The changes are kept in {box.root}" in err
    shutil.rmtree(box.root)


def test_the_review_shows_the_diff_before_asking(fake_sandbox, tmp_path):
    _, confirm = run_sandboxed(tmp_path, answer=False)

    [review] = confirm.reviews
    assert review.startswith("Changes made in the copy (1 changed):")
    assert "-buggy" in review
    assert "+fixed" in review
    shutil.rmtree(fake_sandbox.made[0].root)


def test_applying_at_the_end_changes_the_project(fake_sandbox, tmp_path, capsys):
    exit_code, _ = run_sandboxed(tmp_path, answer=True)

    assert exit_code == 0
    assert (tmp_path / "stats.py").read_bytes() == b"fixed\n"
    assert "applied 1 of 1 changes" in capsys.readouterr().err
    assert not fake_sandbox.made[0].root.exists()  # the copy is cleaned up


def test_no_changes_means_no_question(fake_sandbox, tmp_path, capsys):
    confirm = ReviewAnswer(True)

    main(["hi", "--sandbox"], client=FakeClient(["Hi."]), confirm_apply=confirm)

    assert confirm.reviews == []
    assert "no changes to apply" in capsys.readouterr().err
    assert not fake_sandbox.made[0].root.exists()


WRITE_PYTHON3 = ToolCall("write_file", {"path": "python3", "content": "x\n"})


def python3_becomes_a_link_at_reply(number: int, unopenable):
    """For FakeClient's after_each: from reply `number` on, after the tools
    of the earlier replies have run, the file "python3" behaves as Windows
    sees a link made in the container (decision 81). Any earlier, and
    write_file would refuse to write it."""
    replies = 0

    def after_each() -> None:
        # nonlocal: assign to the outer function's variable. A Java lambda
        # could not; it would need an AtomicInteger.
        nonlocal replies
        replies += 1
        if replies == number:
            unopenable("python3")

    return after_each


def test_links_are_named_when_nothing_else_changed(fake_sandbox, tmp_path, capsys, unopenable):
    confirm = ReviewAnswer(True)
    client = FakeClient(
        [WRITE_PYTHON3, "Done."], after_each=python3_becomes_a_link_at_reply(2, unopenable)
    )

    main(["make a venv", "--sandbox", "--yes"], client=client, confirm_apply=confirm)

    err = capsys.readouterr().err
    assert confirm.reviews == []  # nothing to apply, so no question
    assert "no changes to apply" in err
    assert "not copied back (links): python3" in err
    assert not os.path.lexists(tmp_path / "python3")
    assert not fake_sandbox.made[0].root.exists()


def test_a_long_list_of_names_is_shortened():
    assert short_list(("a",)) == "a"
    assert short_list(tuple("abcdefg")) == "a, b, c, d, e and 2 more"


def test_a_run_that_stops_early_applies_nothing_and_keeps_the_changes(
    fake_sandbox, tmp_path, capsys
):
    class FailsAfterTheEdit(FakeClient):
        def generate(self, messages, system=None, tools=None):
            if self.calls:
                raise ModelError("quota used up", status=429)
            return super().generate(messages, system=system, tools=tools)

    exit_code, confirm = run_sandboxed(
        tmp_path, answer=True, client=FailsAfterTheEdit([EDIT_STATS])
    )

    assert exit_code == 1
    assert confirm.reviews == []  # nobody is asked about a half-finished run
    assert (tmp_path / "stats.py").read_bytes() == b"buggy\n"
    copy_root = fake_sandbox.made[0].root
    assert (copy_root / "stats.py").read_bytes() == b"fixed\n"  # nothing is lost
    err = capsys.readouterr().err
    assert f"the run stopped early, so nothing was applied. The changes so far are in {copy_root}" in err
    assert "Error: quota used up" in err
    shutil.rmtree(copy_root)


def test_without_the_sandbox_there_is_no_copy(fake_sandbox, tmp_path, capsys):
    (tmp_path / "stats.py").write_bytes(b"buggy\n")

    main(["fix the bug", "--yes"], client=FakeClient([EDIT_STATS, "Done."]))

    assert (tmp_path / "stats.py").read_bytes() == b"fixed\n"
    assert "working on a copy" not in capsys.readouterr().err


def test_the_container_is_stopped_even_when_the_run_fails(fake_sandbox):
    class FailingClient:
        def generate(self, messages, system=None, tools=None):
            raise ModelError("quota used up", status=429)

    exit_code = main(["hi", "--sandbox"], client=FailingClient())

    assert exit_code == 1
    assert fake_sandbox.made[0].stopped is True


def test_a_sandbox_that_cannot_start_stops_the_run_before_any_model_call(
    fake_sandbox, capsys
):
    fake_sandbox.fail_to_start = True
    client = FakeClient(["never used"])

    exit_code = main(["hi", "--sandbox"], client=client)

    assert exit_code == 1
    assert "Error: Docker could not start the sandbox container." in capsys.readouterr().err
    assert client.calls == []


def test_without_the_flag_no_container_is_started(fake_sandbox):
    main(["hi"], client=FakeClient(["Hi."]))

    assert fake_sandbox.made == []


# --- Working on a fresh clone with --repo (decisions 78 and 79) ---


def git_out(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8"
    ).stdout.strip()


def test_repo_runs_the_agent_on_a_clone_and_commits_on_a_branch(
    fake_sandbox, source_repo, tmp_path, capsys
):
    exit_code = main(
        ["Fix the bug", "--repo", str(source_repo), "--yes"],
        client=FakeClient([EDIT_STATS, "Done."]),
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == "Done."
    # --repo switched the sandbox on by itself, on the clone and its history.
    [box] = fake_sandbox.made
    root = box.root
    assert root.name.startswith("loopsmith-clone-")
    assert box.git_dir == root / ".git"
    assert (root / "stats.py").read_bytes() == b"fixed\n"
    branch = git_out(root, "rev-parse", "--abbrev-ref", "HEAD")
    assert re.fullmatch(r"loopsmith/fix-the-bug-[0-9a-f]{6}", branch)
    assert f"committed 1 changed file on branch {branch}" in captured.err
    assert "M  stats.py" in captured.err
    assert "nothing was pushed" in captured.err
    message = git_out(root, "log", "-1", "--format=%B")
    assert "How the run ended: finished" in message
    assert "The agent's summary:\nDone." in message
    # The source repository and the folder loopsmith ran in are untouched.
    assert git_out(source_repo, "rev-list", "--count", "HEAD") == "2"
    assert list(tmp_path.iterdir()) == []
    assert "working on a copy" not in captured.err


def test_with_no_changes_nothing_is_committed_and_the_clone_is_removed(
    fake_sandbox, source_repo, capsys
):
    main(["Look around", "--repo", str(source_repo)], client=FakeClient(["Nothing to do."]))

    assert "no changes, so nothing was committed" in capsys.readouterr().err
    assert not fake_sandbox.made[0].root.exists()


def test_links_are_left_out_of_the_commit_and_named(fake_sandbox, source_repo, capsys, unopenable):
    client = FakeClient(
        [EDIT_STATS, WRITE_PYTHON3, "Done."], after_each=python3_becomes_a_link_at_reply(3, unopenable)
    )

    exit_code = main(["Fix the bug", "--repo", str(source_repo), "--yes"], client=client)

    err = capsys.readouterr().err
    assert exit_code == 0
    assert "committed 1 changed file on branch" in err
    assert "M  stats.py" in err
    assert "not committed (links): python3" in err


def test_a_run_stopped_by_the_time_limit_is_still_committed(fake_sandbox, source_repo, clock):
    client = FakeClient(
        [EDIT_STATS, ToolCall("list_files", {}), "Done."],
        after_each=lambda: clock.advance(40),
    )

    exit_code = main(
        ["Fix the bug", "--repo", str(source_repo), "--yes", "--time-limit", "1"],
        client=client,
        clock=clock,
    )

    assert exit_code == 1
    message = git_out(fake_sandbox.made[0].root, "log", "-1", "--format=%B")
    assert "Stopped after 2 steps: the run's time limit of 1 minute ran out." in message
    assert "may not have checked its work" in message
    # A stopped run has no summary of its own; its stop message is the
    # ending already, and is not repeated as one.
    assert "The agent's summary" not in message
    assert message.count("Stopped after 2 steps") == 1


class EditThenFail:
    """Asks for one edit, then fails the way a model call can."""

    def __init__(self):
        self.calls = 0

    def generate(self, messages, system=None, tools=None):
        self.calls += 1
        if self.calls == 1:
            return ModelReply(text="", tool_calls=(EDIT_STATS,))
        raise ModelError("The model server had a problem.", status=500)


def test_work_is_committed_even_when_the_run_fails(fake_sandbox, source_repo, capsys):
    exit_code = main(["Fix the bug", "--repo", str(source_repo), "--yes"], client=EditThenFail())

    assert exit_code == 1
    assert "Error: The model server had a problem." in capsys.readouterr().err
    message = git_out(fake_sandbox.made[0].root, "log", "-1", "--format=%B")
    assert "How the run ended: stopped early, by an error or by Ctrl+C" in message


def test_a_repository_that_cannot_be_cloned_stops_before_anything_starts(
    fake_sandbox, tmp_path, capsys
):
    client = FakeClient(["never used"])

    exit_code = main(["Fix it", "--repo", (tmp_path / "missing").as_uri()], client=client)

    assert exit_code == 1
    assert "Error: Could not clone" in capsys.readouterr().err
    assert fake_sandbox.made == []
    assert client.calls == []


def test_sandbox_options_work_with_repo_alone(fake_sandbox, source_repo):
    main(["Look", "--repo", str(source_repo), "--sandbox-network"], client=FakeClient(["Ok."]))

    assert fake_sandbox.made[0].network


# --- --setup through the CLI (decisions 82 to 84) ---

EGG_INFO = {"pkg.egg-info/PKG-INFO": b"Name: pkg\n"}


def test_setup_runs_before_the_agents_container_starts(fake_sandbox, capsys):
    exit_code = main(["hi", "--sandbox", "--setup", "pip install -e ."], client=FakeClient(["Hi."]))

    err = capsys.readouterr().err
    [box] = fake_sandbox.made
    assert exit_code == 0
    assert box.keep_home is True
    assert box.setup_commands == ["pip install -e ."]
    assert "setup, with the network on (at most 10 minutes): pip install -e ." in err
    assert err.index("setup finished in") < err.index("starting the sandbox container")
    assert box.started


def test_a_failed_setup_ends_the_run_before_any_model_call(fake_sandbox, capsys, monkeypatch):
    output = "".join(f"line {number}\n" for number in range(1, 31)) + "ERROR: no such package\n"
    monkeypatch.setattr(fake_sandbox, "setup_result", CommandResult(1, output))
    client = FakeClient(["never used"])

    exit_code = main(["hi", "--sandbox", "--setup", "pip install nothing"], client=client)

    err = capsys.readouterr().err
    [box] = fake_sandbox.made
    assert exit_code == 1
    assert client.calls == []
    assert "Error: The setup command failed with exit code 1" in err
    assert "so the agent did not start" in err
    assert "[... 11 earlier lines]" in err  # only the last 20 lines are shown
    assert "ERROR: no such package" in err
    assert "line 11\n" not in err
    assert box.stopped and not box.started


def test_a_setup_that_runs_out_of_time_ends_the_run(fake_sandbox, capsys, monkeypatch):
    monkeypatch.setattr(fake_sandbox, "setup_times_out", True)
    client = FakeClient(["never used"])

    exit_code = main(["hi", "--sandbox", "--setup", "sleep 9999"], client=client)

    assert exit_code == 1
    assert client.calls == []
    assert "did not finish within 10 minutes" in capsys.readouterr().err
    assert fake_sandbox.made[0].stopped


def test_setup_gets_ten_minutes_or_the_time_left(fake_sandbox, clock):
    main(["hi", "--sandbox", "--setup", "x"], client=FakeClient(["Hi."]), clock=clock)
    main(
        ["hi", "--sandbox", "--setup", "x", "--time-limit", "2"],
        client=FakeClient(["Hi."]),
        clock=clock,
    )

    assert [box.setup_timeouts for box in fake_sandbox.made] == [[600], [120]]


def test_setup_is_not_started_without_enough_time(fake_sandbox, capsys, clock):
    client = FakeClient(["never used"])

    exit_code = main(
        ["hi", "--sandbox", "--setup", "x", "--time-limit", "0.05"], client=client, clock=clock
    )

    assert exit_code == 1
    assert "leaves too little time for the setup command" in capsys.readouterr().err
    assert fake_sandbox.made[0].setup_commands == []
    assert client.calls == []


def test_setup_needs_a_command(fake_sandbox, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["hi", "--sandbox", "--setup", "  "], client=FakeClient(["never used"]))

    assert exit_info.value.code == 2
    assert "--setup needs a command" in capsys.readouterr().err


def test_what_setup_writes_stays_out_of_the_review(fake_sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(fake_sandbox, "files_setup_makes", EGG_INFO)
    (tmp_path / "stats.py").write_bytes(b"buggy\n")
    confirm = ReviewAnswer(True)

    main(
        ["fix the bug", "--sandbox", "--setup", "pip install -e .", "--yes"],
        client=FakeClient([EDIT_STATS, "Done."]),
        confirm_apply=confirm,
    )

    [review] = confirm.reviews
    assert review.startswith("Changes made in the copy (1 changed):")
    assert "pkg.egg-info" not in review
    assert "  not copied back: 1 file the setup command made or changed" in review.splitlines()
    assert (tmp_path / "stats.py").read_bytes() == b"fixed\n"
    assert not (tmp_path / "pkg.egg-info").exists()


def test_a_failed_setup_leaves_no_copy_behind(fake_sandbox, tmp_path, capsys, monkeypatch):
    # What a failed setup wrote is not the agent's work either, so there is
    # nothing to review and the copy goes.
    monkeypatch.setattr(fake_sandbox, "files_setup_makes", EGG_INFO)
    monkeypatch.setattr(fake_sandbox, "setup_result", CommandResult(1, "failed\n"))

    main(["fix", "--sandbox", "--setup", "pip install -e ."], client=FakeClient(["never used"]))

    assert "no changes to apply" in capsys.readouterr().err
    assert not fake_sandbox.made[0].root.exists()
    assert not (tmp_path / "pkg.egg-info").exists()


def test_what_setup_writes_stays_out_of_the_commit(fake_sandbox, source_repo, capsys, monkeypatch):
    monkeypatch.setattr(fake_sandbox, "files_setup_makes", EGG_INFO)

    exit_code = main(
        ["Fix the bug", "--repo", str(source_repo), "--setup", "pip install -e .", "--yes"],
        client=FakeClient([EDIT_STATS, "Done."]),
    )

    err = capsys.readouterr().err
    root = fake_sandbox.made[0].root
    assert exit_code == 0
    assert fake_sandbox.made[0].setup_commands == ["pip install -e ."]
    assert "committed 1 changed file" in err
    assert "M  stats.py" in err
    assert "not committed: 1 file the setup command made or changed" in err
    untracked = git_out(root, "status", "--porcelain", "--untracked-files=all")
    assert untracked == "?? pkg.egg-info/PKG-INFO"


# --- --pr: push the branch, open a draft pull request (decisions 86 to 88) ---


class FakeGitHub:
    """Stands in for GitHub's API: records each pull request asked for."""

    def __init__(self, error: GitHubError | None = None, comment_error: GitHubError | None = None):
        self.error = error
        self.comment_error = comment_error
        self.opened: list[dict] = []
        self.comments: list[tuple[str, int, str]] = []  # (repository, issue, text)

    def open_draft_pull_request(self, repo, head, base, title, body):
        self.opened.append(
            {"repo": repo.full_name, "head": head, "base": base, "title": title, "body": body}
        )
        if self.error is not None:
            raise self.error
        return f"https://github.com/{repo.full_name}/pull/1"

    def comment_on_issue(self, repo, number, body):
        self.comments.append((repo.full_name, number, body))
        if self.comment_error is not None:
            raise self.comment_error


@pytest.fixture
def github_stand_in(source_repo, tmp_path_factory, monkeypatch):
    """octo/demo, cloned from and pushed to a bare repository on disk instead
    of github.com, and a token in the settings."""
    root = tmp_path_factory.mktemp("github")
    bare = root / "octo" / "demo.git"
    bare.parent.mkdir()
    subprocess.run(
        ["git", "clone", "--quiet", "--bare", str(source_repo), str(bare)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(loopsmith.repo, "GITHUB_ADDRESS", root.as_uri() + "/{name}.git")
    monkeypatch.setenv(GITHUB_TOKEN_VAR, "secret-token")
    return bare


PR_RUN = ["Fix the bug", "--repo", "octo/demo", "--yes", "--pr"]


def pushed_branches(bare) -> str:
    return git_out(bare, "branch", "--list", "loopsmith/*")


def test_pr_pushes_the_branch_and_opens_a_draft_pull_request(
    fake_sandbox, github_stand_in, capsys
):
    github = FakeGitHub()

    exit_code = main(PR_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    err = capsys.readouterr().err
    [opened] = github.opened
    branch = pushed_branches(github_stand_in)
    assert exit_code == 0
    assert re.fullmatch(r"loopsmith/fix-the-bug-[0-9a-f]{6}", branch)
    assert (opened["repo"], opened["head"], opened["base"]) == ("octo/demo", branch, "main")
    assert opened["title"] == "loopsmith: Fix the bug"
    assert "## Task\n\nFix the bug" in opened["body"]
    assert "## How the run ended\n\nfinished" in opened["body"]
    assert "- `M  stats.py`" in opened["body"]
    assert f"pushed branch {branch} to octo/demo" in err
    assert "opened a draft pull request: https://github.com/octo/demo/pull/1" in err
    assert "nothing was pushed" not in err
    assert not fake_sandbox.made[0].root.exists()  # the work is on GitHub now


def test_pr_needs_repo(fake_sandbox, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["hi", "--pr"], client=FakeClient(["never used"]))

    assert exit_info.value.code == 2
    assert "--pr needs --repo with a repository on GitHub" in capsys.readouterr().err


def test_pr_needs_a_repository_on_github(fake_sandbox, source_repo):
    with pytest.raises(SystemExit) as exit_info:
        main(["hi", "--repo", str(source_repo), "--pr"], client=FakeClient(["never used"]))

    assert exit_info.value.code == 2


def test_pr_without_a_token_stops_before_anything_starts(fake_sandbox, capsys):
    client = FakeClient(["never used"])

    exit_code = main(["Fix it", "--repo", "octo/demo", "--pr"], client=client)

    assert exit_code == 1
    assert "Error: --pr needs GITHUB_TOKEN" in capsys.readouterr().err
    assert client.calls == []
    assert fake_sandbox.made == []  # nothing cloned, no sandbox


def test_workflow_changes_are_never_pushed(fake_sandbox, github_stand_in, capsys):
    github = FakeGitHub()
    workflow = ToolCall("write_file", {"path": ".github/workflows/ci.yml", "content": "on: push\n"})

    exit_code = main(PR_RUN, client=FakeClient([workflow, "Done."]), github=github)

    err = capsys.readouterr().err
    assert exit_code == 1
    assert "not pushed: the changes touch .github/workflows/ci.yml" in err
    assert github.opened == []
    assert pushed_branches(github_stand_in) == ""
    assert fake_sandbox.made[0].root.exists()  # the commit is kept


def test_a_failed_push_keeps_the_commit(fake_sandbox, github_stand_in, capsys, monkeypatch):
    def refuse(self, branch, extra_env=None):
        raise RepoError("git push failed: remote: Permission denied")

    monkeypatch.setattr(loopsmith.repo.Clone, "push", refuse)
    github = FakeGitHub()

    exit_code = main(PR_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    err = capsys.readouterr().err
    assert exit_code == 1
    assert "could not push the branch (git push failed: remote: Permission denied)" in err
    assert "The commit is in" in err
    assert github.opened == []
    assert fake_sandbox.made[0].root.exists()


def test_a_refused_pull_request_leaves_the_branch_on_github(fake_sandbox, github_stand_in, capsys):
    refusal = GitHubError("HTTP 422: a pull request for this branch may exist already.")
    github = FakeGitHub(refusal)

    exit_code = main(PR_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    err = capsys.readouterr().err
    branch = pushed_branches(github_stand_in)
    assert exit_code == 1
    assert "could not open the pull request (HTTP 422" in err
    assert f"The branch {branch} is on GitHub" in err
    assert not fake_sandbox.made[0].root.exists()


def test_no_changes_means_no_push_and_no_pull_request(fake_sandbox, github_stand_in):
    github = FakeGitHub()

    exit_code = main(
        ["Look around", "--repo", "octo/demo", "--pr"],
        client=FakeClient(["Nothing to do."]),
        github=github,
    )

    assert exit_code == 0
    assert github.opened == []
    assert pushed_branches(github_stand_in) == ""


class EditThenInterrupt(EditThenFail):
    """Asks for one edit, then the user presses Ctrl+C."""

    def generate(self, messages, system=None, tools=None):
        if self.calls == 1:
            raise KeyboardInterrupt
        return super().generate(messages, system, tools)


def test_ctrl_c_pushes_nothing(fake_sandbox, github_stand_in, capsys):
    github = FakeGitHub()

    exit_code = main(PR_RUN, client=EditThenInterrupt(), github=github)

    assert exit_code == 130
    assert "stopped with Ctrl+C, so nothing was pushed" in capsys.readouterr().err
    assert github.opened == []
    assert pushed_branches(github_stand_in) == ""


def test_the_setup_command_is_named_in_the_pull_request(fake_sandbox, github_stand_in):
    github = FakeGitHub()

    main(
        [*PR_RUN, "--setup", "pip install -e ."],
        client=FakeClient([EDIT_STATS, "Done."]),
        github=github,
    )

    assert "`pip install -e .` ran first, with the network on." in github.opened[0]["body"]


def test_only_a_finished_run_has_a_summary_in_the_pull_request(
    fake_sandbox, github_stand_in, clock
):
    # Seen live on 2026-12-13: a stopped run's description gave its stop
    # message twice, once as the ending and once as "the agent's summary".
    finished, stopped = FakeGitHub(), FakeGitHub()
    main(PR_RUN, client=FakeClient([EDIT_STATS, "Fixed the bug."]), github=finished)
    slow = FakeClient(
        [EDIT_STATS, ToolCall("list_files", {}), "Done."], after_each=lambda: clock.advance(40)
    )
    main([*PR_RUN, "--time-limit", "1"], client=slow, clock=clock, github=stopped)

    assert "## The agent's summary\n\nFixed the bug." in finished.opened[0]["body"]
    body = stopped.opened[0]["body"]
    assert "## The agent's summary" not in body
    assert body.count("Stopped after 2 steps") == 1
    assert "may not have checked its work" in body


# --- --issue: the issue that asked for the run (decisions 89 and 90) ---

ISSUE_RUN = [*PR_RUN, "--issue", "7"]


def test_the_pull_request_names_the_issue_and_the_issue_hears_back(
    fake_sandbox, github_stand_in, capsys
):
    github = FakeGitHub()

    exit_code = main(ISSUE_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    assert exit_code == 0
    assert github.opened[0]["body"].startswith("Asked for in #7.")
    [(repo, number, comment)] = github.comments
    assert (repo, number) == ("octo/demo", 7)
    assert comment.startswith("**loopsmith** ran on this issue.")
    assert "Draft pull request: https://github.com/octo/demo/pull/1" in comment
    assert "How the run ended: finished" in comment
    assert "commented on issue #7" in capsys.readouterr().err


def test_without_issue_nothing_is_commented(fake_sandbox, github_stand_in):
    github = FakeGitHub()

    main(PR_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    assert github.comments == []


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--issue", "7"], "--issue only works with --pr"),
        ([*PR_RUN[1:], "--issue", "0"], "is not an issue number"),
        ([*PR_RUN[1:], "--issue", "abc"], "is not an issue number"),
    ],
)
def test_issue_needs_pr_and_a_number(fake_sandbox, capsys, flags, message):
    with pytest.raises(SystemExit) as exit_info:
        main(["Fix it", *flags], client=FakeClient(["never used"]))

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_the_issue_hears_when_nothing_changed(fake_sandbox, github_stand_in):
    github = FakeGitHub()

    main(
        ["Look", "--repo", "octo/demo", "--pr", "--issue", "7"],
        client=FakeClient(["Nothing to do."]),
        github=github,
    )

    [(_, _, comment)] = github.comments
    assert "No files were changed, so there is no pull request." in comment


def test_the_issue_hears_why_workflow_changes_were_not_pushed(fake_sandbox, github_stand_in):
    github = FakeGitHub()
    workflow = ToolCall("write_file", {"path": ".github/workflows/ci.yml", "content": "on: push\n"})

    main(ISSUE_RUN, client=FakeClient([workflow, "Done."]), github=github)

    [(_, _, comment)] = github.comments
    assert "touch .github/workflows/ci.yml, so they were not pushed" in comment


def test_the_issue_hears_about_an_error_and_the_work_kept(fake_sandbox, github_stand_in):
    # The model failed after one edit: the edit is still committed and
    # offered as a draft, and the comment says both.
    github = FakeGitHub()

    exit_code = main(ISSUE_RUN, client=EditThenFail(), github=github)

    [(_, _, comment)] = github.comments
    assert exit_code == 1
    assert "Draft pull request: https://github.com/octo/demo/pull/1" in comment
    assert "The run stopped with an error: The model server had a problem." in comment


class FailsAtOnce:
    """Fails the first model call, before the agent has answered at all."""

    def generate(self, messages, system=None, tools=None):
        raise ModelError("The model server had a problem.", status=500)


def test_the_issue_hears_when_the_agent_never_answered(fake_sandbox, github_stand_in):
    # On 2026-12-13 Google's overload ended both Actions runs before the
    # agent's first answer, and the comment still said "worked on this
    # issue" (decision 92).
    github = FakeGitHub()

    exit_code = main(ISSUE_RUN, client=FailsAtOnce(), github=github)

    [(_, _, comment)] = github.comments
    assert exit_code == 1
    assert comment.startswith("**loopsmith** ran on this issue.")
    assert "No files were changed, so there is no pull request." in comment
    assert "The run stopped with an error: The model server had a problem." in comment


def test_ctrl_c_comments_nothing(fake_sandbox, github_stand_in):
    github = FakeGitHub()

    main(ISSUE_RUN, client=EditThenInterrupt(), github=github)

    assert github.comments == []


def test_a_failed_comment_changes_nothing_else(fake_sandbox, github_stand_in, capsys):
    github = FakeGitHub(comment_error=GitHubError("HTTP 403: the token may not comment."))

    exit_code = main(ISSUE_RUN, client=FakeClient([EDIT_STATS, "Done."]), github=github)

    assert exit_code == 0  # the pull request is open; the comment was extra
    assert "could not comment on issue #7 (HTTP 403" in capsys.readouterr().err


# --- --report: how the run went, for another program (decision 93) ---


@pytest.fixture
def report(tmp_path_factory):
    return tmp_path_factory.mktemp("report") / "run.json"


def test_the_report_says_where_the_work_is(fake_sandbox, source_repo, report):
    main(
        ["Fix the bug", "--repo", str(source_repo), "--yes", "--report", str(report)],
        client=FakeClient([EDIT_STATS, "Done."]),
    )

    found = json.loads(report.read_bytes())
    root = Path(found["folder"])
    assert root == fake_sandbox.made[0].root
    assert found["branch"] == git_out(root, "rev-parse", "--abbrev-ref", "HEAD")
    assert found["commit"] == git_out(root, "rev-parse", "--short", "HEAD")
    assert found["changed_files"] == ["M  stats.py"]


def test_the_report_of_a_run_that_changed_nothing_names_no_folder(
    fake_sandbox, source_repo, report
):
    main(
        ["Look", "--repo", str(source_repo), "--report", str(report)],
        client=FakeClient(["Nothing to do."]),
    )

    found = json.loads(report.read_bytes())
    assert found["outcome"] == "finished"
    assert (found["folder"], found["branch"], found["changed_files"]) == (None, None, [])


def test_the_report_of_a_failed_run_still_has_its_work(fake_sandbox, source_repo, report):
    main(
        ["Fix the bug", "--repo", str(source_repo), "--yes", "--report", str(report)],
        client=EditThenFail(),
    )

    found = json.loads(report.read_bytes())
    assert (found["outcome"], found["error"]["kind"]) == ("error", "model")
    assert found["changed_files"] == ["M  stats.py"]
    assert Path(found["folder"]).is_dir()


def test_a_failed_setup_is_reported_as_one(fake_sandbox, source_repo, report, monkeypatch):
    monkeypatch.setattr(fake_sandbox, "setup_result", CommandResult(1, "no such package\n"))

    main(
        ["Fix", "--repo", str(source_repo), "--setup", "pip install x", "--report", str(report)],
        client=FakeClient(["never used"]),
    )

    found = json.loads(report.read_bytes())
    assert (found["outcome"], found["error"]["kind"]) == ("error", "setup")
    assert found["model_calls"] == 0


def test_the_report_names_the_pull_request(fake_sandbox, github_stand_in, report):
    main(
        [*PR_RUN, "--report", str(report)],
        client=FakeClient([EDIT_STATS, "Done."]),
        github=FakeGitHub(),
    )

    found = json.loads(report.read_bytes())
    assert found["pull_request"] == "https://github.com/octo/demo/pull/1"
    assert found["folder"] is None  # the work is on GitHub now
    assert found["branch"] == pushed_branches(github_stand_in)


def test_a_finished_run_without_its_pull_request_says_why(fake_sandbox, github_stand_in, report):
    # The agent did its part, so the outcome is "finished"; the exit code
    # and the note say the pull request is missing.
    main(
        [*PR_RUN, "--report", str(report)],
        client=FakeClient([EDIT_STATS, "Done."]),
        github=FakeGitHub(error=GitHubError("HTTP 422: no")),
    )

    found = json.loads(report.read_bytes())
    assert (found["outcome"], found["exit_code"]) == ("finished", 1)
    assert found["pull_request"] is None
    assert "the pull request could not be opened: HTTP 422: no" in found["notes"][0]


def test_a_copy_that_was_not_applied_is_in_the_report(fake_sandbox, tmp_path, report):
    (tmp_path / "stats.py").write_bytes(b"buggy\n")

    main(
        ["Fix the bug", "--sandbox", "--yes", "--report", str(report)],
        client=FakeClient([EDIT_STATS, "Done."]),
        confirm_apply=ReviewAnswer(False),
    )

    folder = Path(json.loads(report.read_bytes())["folder"])
    assert (folder / "stats.py").read_bytes() == b"fixed\n"
