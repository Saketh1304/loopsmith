"""Tests for working on a fresh clone. They use real git on small
repositories in pytest's folders, never the network (decision 78)."""

import errno
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from loopsmith.config import API_KEY_VAR, GITHUB_TOKEN_VAR
from loopsmith.github import push_environment
from loopsmith.repo import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    LOCAL_EXCLUDES,
    Clone,
    RepoError,
    branch_name,
    clone_url,
    commit_message,
    remove_tree,
    run_git,
    shorten,
    touching_workflows,
)
from loopsmith.sandbox.working_copy import SetupWrites, file_fingerprints


def git_out(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8"
    ).stdout.strip()


def clones_left() -> list[Path]:
    return list(Path(tempfile.gettempdir()).glob("loopsmith-clone-*"))


@pytest.fixture
def clone(source_repo):
    made = Clone.create(str(source_repo))
    yield made
    made.remove()


# --- Where to clone from ---


def test_owner_slash_name_means_a_repository_on_github():
    assert clone_url("octocat/hello-world") == "https://github.com/octocat/hello-world.git"
    assert clone_url("octocat/hello-world.git") == "https://github.com/octocat/hello-world.git"


def test_full_addresses_are_used_as_they_are():
    for address in ("https://gitlab.com/group/project.git", "git@github.com:owner/name.git"):
        assert clone_url(address) == address


def test_a_local_folder_is_cloned_through_a_file_url(source_repo):
    # Cloned like a remote: shallow, and sharing no files with the original.
    assert clone_url(str(source_repo)) == source_repo.resolve().as_uri()


def test_a_local_folder_wins_over_the_github_short_form(tmp_path, monkeypatch):
    (tmp_path / "owner" / "name").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    assert clone_url("owner/name").startswith("file:")


# --- Cloning (decision 80) ---


def test_the_clone_is_shallow_exact_and_holds_no_credentials(source_repo):
    made = Clone.create(str(source_repo))
    try:
        # Byte for byte: \n stays \n even where Git for Windows would
        # otherwise write \r\n.
        stats = (made.root / "stats.py").read_bytes()
        assert stats == b"def mean(xs):\n    return sum(xs) / len(xs)\n"
        assert git_out(made.root, "rev-list", "--count", "HEAD") == "1"  # latest commit only
        assert made.base_branch == "main"
        assert git_out(made.root, "config", "--get", "core.autocrlf") == "false"
        assert git_out(made.root, "remote", "get-url", "origin") == source_repo.resolve().as_uri()
        assert "credential" not in (made.root / ".git" / "config").read_text(encoding="utf-8")
    finally:
        made.remove()

    # git's object files are read-only; removing still works, on Windows too.
    assert not made.root.exists()


def test_tool_folders_and_secrets_are_excluded_in_the_clone_only(clone):
    exclude = (clone.root / ".git" / "info" / "exclude").read_text(encoding="utf-8")

    assert all(pattern in exclude for pattern in LOCAL_EXCLUDES)
    assert git_out(clone.root, "status", "--porcelain") == ""  # the list is not a project file


def test_a_repository_that_cannot_be_cloned_is_a_clear_error(tmp_path):
    with pytest.raises(RepoError, match="Could not clone .* Check the address"):
        Clone.create((tmp_path / "missing").as_uri())

    assert clones_left() == []


def test_missing_git_is_a_clear_error():
    def no_git(args, cwd, timeout):
        raise FileNotFoundError("git")

    with pytest.raises(RepoError, match="git is not installed"):
        Clone.create("owner/name", run_git=no_git)

    assert clones_left() == []


def test_a_clone_that_takes_too_long_is_a_clear_error():
    def slow(args, cwd, timeout):
        raise subprocess.TimeoutExpired(args, timeout)

    with pytest.raises(RepoError, match="took longer than 300 seconds"):
        Clone.create("owner/name", run_git=slow)

    assert clones_left() == []


def test_the_clone_switches_off_stored_passwords_and_sign_in_windows():
    seen = {}

    def recording(args, cwd, timeout):
        seen["args"] = args
        return 128, "fatal: could not read Username for 'https://github.com'"

    with pytest.raises(RepoError):
        Clone.create("owner/private", run_git=recording)

    assert seen["args"][:3] == ["-c", "credential.helper=", "clone"]
    assert ["--depth", "1"] == seen["args"][4:6]


def test_git_runs_without_prompts_and_without_the_api_key(monkeypatch):
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setenv(API_KEY_VAR, "super-secret")
    monkeypatch.setattr(subprocess, "run", fake_run)

    run_git(["status"], None, 5)

    environment = captured["env"]
    assert environment["GIT_TERMINAL_PROMPT"] == "0"
    assert environment["GCM_INTERACTIVE"] == "never"
    assert API_KEY_VAR not in environment
    assert captured["stdin"] == subprocess.DEVNULL


def test_git_gets_neither_secret_but_can_be_given_extra_settings(monkeypatch):
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setenv(GITHUB_TOKEN_VAR, "github-secret")
    monkeypatch.setattr(subprocess, "run", fake_run)

    run_git(["push"], None, 5, extra_env={"GIT_CONFIG_COUNT": "1"})

    assert GITHUB_TOKEN_VAR not in captured["env"]
    assert captured["env"]["GIT_CONFIG_COUNT"] == "1"


def test_git_can_be_given_text_to_read(monkeypatch):
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    run_git(["check-ignore", "--stdin", "-z"], None, 5, "a.py\0")

    assert captured["input"] == "a.py\0"
    assert "stdin" not in captured  # subprocess.run refuses both at once


# --- Committing (decision 79) ---


def test_changes_are_committed_on_a_new_branch_by_loopsmith(clone):
    (clone.root / "stats.py").write_bytes(b"fixed\n")
    (clone.root / "new.py").write_bytes(b"print('new')\n")
    (clone.root / "README.md").unlink()

    committed = clone.commit("loopsmith/fix-abc123", "loopsmith: fix\n\nBody.\n")

    assert committed.branch == "loopsmith/fix-abc123"
    assert sorted(committed.files) == ["A  new.py", "D  README.md", "M  stats.py"]
    assert committed.commit == git_out(clone.root, "rev-parse", "--short", "HEAD")
    assert git_out(clone.root, "rev-parse", "--abbrev-ref", "HEAD") == "loopsmith/fix-abc123"
    identity = f"{AUTHOR_NAME} <{AUTHOR_EMAIL}>"
    assert git_out(clone.root, "log", "-1", "--format=%an <%ae>|%cn <%ce>") == f"{identity}|{identity}"
    assert git_out(clone.root, "log", "-1", "--format=%B") == "loopsmith: fix\n\nBody."


def test_tool_folders_and_secrets_stay_out_of_the_commit(clone):
    (clone.root / "stats.py").write_bytes(b"fixed\n")
    for junk in (
        "__pycache__/stats.cpython-312.pyc",
        ".pytest_cache/v/cache/lastfailed",
        "node_modules/left-pad/index.js",
        ".env",
        "backend/.env.local",
    ):
        path = clone.root / junk
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    (clone.root / ".env.example").write_bytes(b"GEMINI_API_KEY=\n")  # a key-free template

    committed = clone.commit("loopsmith/t-1", "msg")

    assert sorted(committed.files) == ["A  .env.example", "M  stats.py"]


def test_nothing_changed_means_no_commit_and_no_branch(clone):
    assert clone.commit("loopsmith/t-1", "msg") is None

    assert git_out(clone.root, "branch", "--list", "loopsmith/*") == ""
    assert git_out(clone.root, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def as_if_git_settings_said(monkeypatch, settings: dict[str, str]) -> None:
    """Set git settings through the environment, as a user's own git
    settings would: they apply to every git command, but a `-c` on the
    command line still wins."""
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings)))
    for index, (key, value) in enumerate(settings.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", value)


def plain_commit_works(repo: Path) -> bool:
    attempt = subprocess.run(
        ["git", "-c", "user.name=x", "-c", "user.email=x@example.invalid",
         "commit", "--allow-empty", "-m", "check"],
        cwd=repo, capture_output=True,
    )  # fmt: skip
    return attempt.returncode == 0


def test_the_users_own_commit_signing_does_not_apply(clone, monkeypatch):
    # A signature would say the user vouches for code they have not read.
    as_if_git_settings_said(
        monkeypatch, {"commit.gpgsign": "true", "gpg.program": "no-such-signing-program"}
    )
    assert not plain_commit_works(clone.root)  # the settings really are in force
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    assert clone.commit("loopsmith/t-1", "msg") is not None


def test_the_users_own_pre_commit_hook_does_not_apply(clone, tmp_path, monkeypatch):
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    hook = hooks / "pre-commit"
    hook.write_bytes(b"#!/bin/sh\nexit 1\n")  # rejects every commit
    hook.chmod(0o755)
    as_if_git_settings_said(monkeypatch, {"core.hooksPath": hooks.as_posix()})
    assert not plain_commit_works(clone.root)  # the hook really runs
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    assert clone.commit("loopsmith/t-1", "msg") is not None


# --- Links (decision 81) ---


def test_links_are_left_out_of_the_commit_and_named(clone, symlink):
    (clone.root / "stats.py").write_bytes(b"fixed\n")
    (clone.root / "real").mkdir()
    (clone.root / "real" / "a.py").write_bytes(b"x\n")
    symlink(clone.root / "link.py", "stats.py")
    symlink(clone.root / "folder-link", "real")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert sorted(committed.files) == ["A  real/a.py", "M  stats.py"]
    assert committed.links == ("folder-link", "link.py")
    assert git_out(clone.root, "ls-files") == "README.md\nreal/a.py\nstats.py"


def test_what_this_machine_cannot_open_is_left_out_of_the_commit(clone, unopenable):
    # How Windows sees what `python -m venv env` makes in the container.
    # Before decision 81, git stopped the whole commit with "unable to
    # index file 'env/bin/python3'", so none of the agent's work was saved.
    (clone.root / "stats.py").write_bytes(b"fixed\n")
    (clone.root / "env" / "bin").mkdir(parents=True)
    (clone.root / "env" / "bin" / "python3").write_bytes(b"x\n")
    (clone.root / "env" / "pyvenv.cfg").write_bytes(b"home = /usr/local/bin\n")
    unopenable("python3")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert sorted(committed.files) == ["A  env/pyvenv.cfg", "M  stats.py"]
    assert committed.links == ("env/bin/python3",)
    untracked = git_out(clone.root, "status", "--porcelain", "--untracked-files=all")
    assert untracked == "?? env/bin/python3"


def test_nothing_but_links_means_no_commit(clone, unopenable):
    (clone.root / "python3").write_bytes(b"x\n")
    unopenable("python3")

    assert clone.commit("loopsmith/t-1", "msg") is None


def test_removing_gets_past_a_folder_it_cannot_open(tmp_path, monkeypatch):
    # On Windows, a link to a folder made inside the container cannot be
    # opened, only deleted. Making it writable and trying again, as for
    # git's read-only files, failed again and stopped the whole removal,
    # leaving the clone behind (decision 81).
    root = tmp_path / "clone"
    (root / "env" / "lib64").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_bytes(b"x\n")
    real_scandir = os.scandir

    def scandir(path="."):
        if isinstance(path, (str, os.PathLike)) and Path(path).name == "lib64":
            raise OSError(errno.EINVAL, "The file cannot be accessed by the system", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)

    remove_tree(root)

    assert not root.exists()


# --- What the setup command wrote (decision 84) ---


def run_fake_setup(clone, make_changes) -> None:
    """Record what `make_changes` does to the clone as the setup's work."""
    before = file_fingerprints(clone.root)
    make_changes()
    clone.setup_writes = SetupWrites.between(before, file_fingerprints(clone.root))


def test_what_setup_made_or_changed_stays_out_of_the_commit(clone):
    def setup():
        (clone.root / "pkg.egg-info").mkdir()
        (clone.root / "pkg.egg-info" / "PKG-INFO").write_bytes(b"Name: pkg\n")
        (clone.root / "README.md").write_bytes(b"# rewritten by setup\n")

    run_fake_setup(clone, setup)
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert committed.files == ("M  stats.py",)
    assert committed.setup == ("README.md", "pkg.egg-info/PKG-INFO")
    left = git_out(clone.root, "status", "--porcelain", "--untracked-files=all")
    assert left == "M README.md\n?? pkg.egg-info/PKG-INFO"  # git_out strips the first space
    assert not (clone.root / ".git" / "loopsmith-pathspecs").exists()


def ignore_in_clone(clone, pattern: str) -> None:
    """An ignore rule, as the repository's own .gitignore would have."""
    with (clone.root / ".git" / "info" / "exclude").open("a", encoding="utf-8") as handle:
        handle.write(f"{pattern}\n")


def test_setups_files_that_git_ignores_do_not_break_the_commit(clone):
    # Seen live on 2026-12-12: `pip install -e .` wrote src/*.egg-info,
    # which loopsmith's own .gitignore ignores. Naming an ignored path in
    # `git add`, even to leave it out, makes git refuse: "The following
    # paths are ignored ... Use -f if you really want to add them."
    ignore_in_clone(clone, "*.egg-info/")

    def setup():
        (clone.root / "pkg.egg-info").mkdir()
        (clone.root / "pkg.egg-info" / "PKG-INFO").write_bytes(b"Name: pkg\n")

    run_fake_setup(clone, setup)
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert committed.files == ("M  stats.py",)
    assert committed.setup == ("pkg.egg-info/PKG-INFO",)


def test_a_link_in_an_ignored_folder_does_not_break_the_commit(clone, unopenable):
    # The same for a link: a venv the repository ignores (decision 81).
    ignore_in_clone(clone, "env/")
    (clone.root / "env" / "bin").mkdir(parents=True)
    (clone.root / "env" / "bin" / "python3").write_bytes(b"x\n")
    unopenable("python3")
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert committed.files == ("M  stats.py",)
    assert committed.links == ("env/bin/python3",)


def test_a_failed_git_command_shows_its_error_not_its_hints(tmp_path):
    output = (
        "The following paths are ignored by one of your .gitignore files:\n"
        "src/pkg.egg-info\n"
        "hint: Use -f if you really want to add them.\n"
        "hint: Turn this message off by running\n"
        'hint: "git config advice.addIgnoredFile false"\n'
    )
    clone = Clone("x", tmp_path, "main", run_git=lambda args, cwd, timeout: (1, output))

    with pytest.raises(RepoError) as error_info:
        clone.commit("loopsmith/t-1", "msg")

    message = str(error_info.value)
    assert "The following paths are ignored" in message
    assert "src/pkg.egg-info" in message
    assert "hint:" not in message


def test_nothing_but_setups_work_means_no_commit(clone):
    run_fake_setup(clone, lambda: (clone.root / "README.md").write_bytes(b"# by setup\n"))

    assert clone.commit("loopsmith/t-1", "msg") is None


def test_any_number_of_paths_can_be_left_out(clone):
    # 300 long paths as pathspecs would pass the 32,767 characters a Windows
    # command line holds; in a file they always fit (decision 84).
    def setup():
        (clone.root / "generated").mkdir()
        for number in range(300):
            (clone.root / "generated" / f"{number:03d}-{'x' * 80}.txt").write_bytes(b"x\n")

    run_fake_setup(clone, setup)
    (clone.root / "stats.py").write_bytes(b"fixed\n")

    committed = clone.commit("loopsmith/t-1", "msg")

    assert committed.files == ("M  stats.py",)
    assert len(committed.setup) == 300


# --- Pushing, for --pr (decisions 86 to 88) ---


@pytest.fixture
def bare_remote(source_repo, tmp_path):
    """A bare copy of source_repo, standing in for GitHub: pushes land here.
    A bare repository is how a server keeps one, without working files."""
    bare = tmp_path / "remote.git"
    subprocess.run(
        ["git", "clone", "--quiet", "--bare", str(source_repo), str(bare)],
        check=True,
        capture_output=True,
    )
    return bare


def test_the_branch_is_pushed_to_where_the_clone_came_from(bare_remote):
    clone = Clone.create(str(bare_remote))
    try:
        (clone.root / "stats.py").write_bytes(b"fixed\n")
        committed = clone.commit("loopsmith/fix-abc123", "msg")

        clone.push(committed.branch, push_environment("secret-token"))

        assert git_out(bare_remote, "branch", "--list", "loopsmith/*") == "loopsmith/fix-abc123"
        pushed = git_out(bare_remote, "rev-parse", "loopsmith/fix-abc123")
        assert pushed == git_out(clone.root, "rev-parse", "HEAD")
    finally:
        clone.remove()


def test_a_branch_that_exists_is_never_overwritten(bare_remote):
    first, second = Clone.create(str(bare_remote)), Clone.create(str(bare_remote))
    try:
        for clone, content in ((first, b"one\n"), (second, b"two\n")):
            (clone.root / "stats.py").write_bytes(content)
            clone.commit("loopsmith/same-abc123", "msg")
        first.push("loopsmith/same-abc123")

        with pytest.raises(RepoError, match="git push failed"):
            second.push("loopsmith/same-abc123")
    finally:
        first.remove()
        second.remove()


def test_the_token_never_reaches_the_command_line(tmp_path):
    seen = []

    def fake_git(args, cwd, timeout, input_text=None, extra_env=None):
        seen.append((args, extra_env))
        return 0, ""

    clone = Clone("octo/demo", tmp_path, "main", run_git=fake_git)

    clone.push("loopsmith/fix-abc123", push_environment("secret-token", {}))

    [(args, extra_env)] = seen
    branch = "refs/heads/loopsmith/fix-abc123"
    assert args == ["-c", "credential.helper=", "push", "--quiet", "origin", f"{branch}:{branch}"]
    assert "secret-token" not in " ".join(args)
    assert extra_env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"


def test_the_commits_paths_are_listed_for_the_workflow_check(clone):
    (clone.root / ".github" / "workflows").mkdir(parents=True)
    (clone.root / ".github" / "workflows" / "ci.yml").write_bytes(b"on: push\n")
    (clone.root / "stats.py").write_bytes(b"fixed\n")
    clone.commit("loopsmith/t-1", "msg")

    paths = clone.changed_paths()

    assert sorted(paths) == [".github/workflows/ci.yml", "stats.py"]
    assert touching_workflows(paths) == [".github/workflows/ci.yml"]


def test_only_github_workflows_count_as_workflows():
    paths = [".github/workflows/ci.yml", ".github/dependabot.yml", "docs/.github/workflows/x.yml"]

    assert touching_workflows(paths) == [".github/workflows/ci.yml"]


# --- Names and messages ---


def test_a_branch_name_comes_from_the_task():
    name = branch_name("Fix the median() bug in stats.py!", suffix="3f9a1c")

    assert name == "loopsmith/fix-the-median-bug-in-stats-py-3f9a1c"


def test_a_long_task_is_cut_at_a_whole_word():
    slug = branch_name("make " * 30, suffix="abcdef").removeprefix("loopsmith/")

    assert slug.endswith("-make-abcdef")
    assert len(slug.removesuffix("-abcdef")) <= 40


def test_the_random_part_keeps_two_runs_of_one_task_apart():
    names = {branch_name("fix it") for _ in range(5)}

    assert len(names) == 5
    assert all(re.fullmatch(r"loopsmith/fix-it-[0-9a-f]{6}", name) for name in names)


@pytest.mark.parametrize("task", ["Fix the bug", "  ", "a/b..c~^:", "ünïcödé ✓", "x" * 200])
def test_every_branch_name_is_one_git_accepts(task):
    name = branch_name(task)

    checked = subprocess.run(["git", "check-ref-format", "--branch", name], capture_output=True)
    assert checked.returncode == 0, name


def test_the_commit_message_says_what_was_asked_and_how_the_run_ended():
    message = commit_message(
        "Fix the median bug\nin stats.py", "finished", "Changed middle + 1 to middle - 1."
    )

    title, _, body = message.partition("\n\n")
    assert title == "loopsmith: Fix the median bug"
    assert "Task: Fix the median bug\nin stats.py" in body
    assert "How the run ended: finished" in body
    assert "The agent's summary:\nChanged middle + 1 to middle - 1." in body
    assert body.rstrip().endswith("not yet reviewed by a person.")


def test_a_long_title_is_shortened_at_a_whole_word():
    # The live run of 2026-12-12 got "...Find the bug in st...".
    task = (
        "The tests in examples/buggy_stats fail. Find the bug in stats.py, fix it, "
        "and run the tests in that folder to confirm."
    )

    title = commit_message(task, "finished", "").splitlines()[0]

    assert title == "loopsmith: The tests in examples/buggy_stats fail. Find the bug in..."
    assert len(title) <= 72


def test_a_title_of_one_long_word_is_still_cut():
    assert shorten("x" * 100, 72) == "x" * 69 + "..."
