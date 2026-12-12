"""Working on a fresh clone of a repository (phase 4, step 2).

With --repo, loopsmith clones the repository into a temporary folder on
this machine, and the agent works there, in the sandbox as always. The
fresh clone is the working copy, as decision 68 foresaw: nothing is copied
back. At the end loopsmith commits the changes on a new branch in the
clone (decisions 78 and 79). Pushing that branch is step 4.

The clone is made on this machine, never inside the container: in step 4
it will need a token, and a token inside the box could be read by any
command (decision 48). git is driven through its command-line program, as
Docker is, so loopsmith still needs no Python packages.
"""

import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from loopsmith.config import without_secrets
from loopsmith.links import walk
from loopsmith.sandbox.working_copy import SetupWrites
from loopsmith.secret_files import SKIPPED_FOLDERS

# The commits are by loopsmith, not by the person who ran it, who did not
# write the code (decision 79). ".invalid" is a reserved name that can never
# exist, so the address can never belong to anyone.
AUTHOR_NAME = "loopsmith"
AUTHOR_EMAIL = "noreply@loopsmith.invalid"

BRANCH_PREFIX = "loopsmith/"
MAX_SLUG_CHARS = 40

CLONE_TIMEOUT_SECONDS = 300
GIT_TIMEOUT_SECONDS = 60

# Written into the clone's .git/info/exclude, an ignore list that belongs to
# this clone alone and is never committed. Tool folders and secrets files
# stay out of the commit whatever the repository's own .gitignore says. It
# only affects files git does not track yet.
LOCAL_EXCLUDES = [
    *sorted(f"{name}/" for name in SKIPPED_FOLDERS if name != ".git"),
    ".env",
    ".env.*",
    "!.env.example",
]

# "owner/name", the short way to name a GitHub repository.
GITHUB_SHORT_FORM = re.compile(r"^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$")

# (the words after `git`, the folder to run in or None, a time limit or None,
# optionally text for git to read on its standard input, and optionally
# extra environment variables) -> (exit code, output). Raises
# subprocess.TimeoutExpired when the time runs out, and FileNotFoundError
# when git is not installed.
GitRunner = Callable[..., tuple[int, str]]

# Where "owner/name" points. Tests point it at local repositories.
GITHUB_ADDRESS = "https://github.com/{name}.git"

# Changes under this folder are never pushed (decision 88).
WORKFLOWS_FOLDER = ".github/workflows/"

PUSH_TIMEOUT_SECONDS = 120


class RepoError(Exception):
    """A repository could not be cloned or committed to."""


def run_git(
    args: list[str],
    cwd: Path | None,
    timeout_seconds: int | None,
    input_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str]:
    # Without loopsmith's secrets; a push gets the token in `extra_env`, in
    # a form only git reads (decision 87).
    environment = without_secrets(os.environ)
    # Never ask for a user name or a password: an unattended run has nobody
    # to answer, and a sign-in window would make it hang (decision 80).
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["GCM_INTERACTIVE"] = "never"
    environment.update(extra_env or {})
    # Standard input is closed, unless there is text for git to read there.
    feed = {"stdin": subprocess.DEVNULL} if input_text is None else {"input": input_text}
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=environment,
        **feed,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_seconds,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode, completed.stdout or ""


def clone_url(source: str) -> str:
    """The address git clones from.

    A local folder comes first, as a file:// URL, so git clones it the way
    it clones a remote: shallow, and without sharing files with it. Then
    "owner/name" means that repository on GitHub. Anything else, such as an
    https or ssh address, goes to git as it is.
    """
    folder = Path(source)
    if folder.is_dir():
        return folder.resolve().as_uri()
    if GITHUB_SHORT_FORM.match(source):
        return GITHUB_ADDRESS.format(name=source.removesuffix(".git"))
    return source


def branch_name(task: str, suffix: str | None = None) -> str:
    """loopsmith/<the first words of the task>-<6 random hex characters>.

    Only a-z, 0-9 and hyphens, so it is always a valid branch name. The
    random part keeps two runs of the same task apart.
    """
    slug = ""
    for word in re.findall(r"[a-z0-9]+", task.lower()):
        longer = f"{slug}-{word}" if slug else word
        if len(longer) > MAX_SLUG_CHARS:
            break
        slug = longer
    return f"{BRANCH_PREFIX}{slug or 'task'}-{suffix or uuid.uuid4().hex[:6]}"


# git's tools show about this much of a commit's first line; it is also
# the pull request's title.
MAX_TITLE_CHARS = 72


def shorten(text: str, limit: int) -> str:
    """`text`, or as many whole words of it as fit with "..." after them.
    The live run of 2026-12-12 showed a title cut mid-word ("...in st...")."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 3]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,;:-") + "..."


def touching_workflows(paths: list[str]) -> list[str]:
    """The paths under .github/workflows. Once pushed, a change there can
    run on GitHub with the repository's secrets (decision 88)."""
    return [path for path in paths if path.startswith(WORKFLOWS_FOLDER)]


def commit_message(task: str, ending: str, summary: str) -> str:
    """A title from the task, then the task, how the run ended, the agent's
    own summary, and who wrote the change."""
    lines = task.strip().splitlines()
    title = shorten(f"loopsmith: {lines[0] if lines else 'task'}", MAX_TITLE_CHARS)
    parts = [f"Task: {task.strip()}", f"How the run ended: {ending}"]
    if summary.strip():
        parts.append(f"The agent's summary:\n{summary.strip()}")
    parts.append("Written by loopsmith, a coding agent, and not yet reviewed by a person.")
    return title + "\n\n" + "\n\n".join(parts) + "\n"


def remove_tree(path: Path) -> None:
    """Delete a folder, as far as possible; never raises.

    git makes its object files read-only, and Windows refuses to delete a
    read-only file, so each one is made writable and tried again. A folder
    left behind in the temporary folder does no harm.
    """

    def make_writable_and_retry(function, target, _error):
        if function is os.scandir:
            # A folder this machine cannot open: on Windows, a link to a
            # folder made inside the container (decision 81). Trying again
            # fails the same way; rmtree goes on and deletes the link itself
            # with os.rmdir, which works on it.
            return
        os.chmod(target, stat.S_IWRITE)
        function(target)

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=make_writable_and_retry)
        else:
            shutil.rmtree(path, onerror=make_writable_and_retry)
    except OSError:
        pass


def _last_lines(output: str, count: int = 3) -> str:
    # git's "hint:" lines come last and would hide the actual error, as
    # they did in the live run of 2026-12-12.
    lines = [
        line
        for line in output.strip().splitlines()
        if line.strip() and not line.startswith("hint:")
    ]
    return " ".join(lines[-count:]) or "(no output)"


@dataclass(frozen=True)
class CommitResult:
    branch: str
    commit: str  # the short hash
    files: tuple[str, ...]  # "M  stats.py": git's letter for the change, then the path
    # Links left out of the commit: they point at paths inside the
    # container, and on Windows git cannot even read one made there
    # (decision 81).
    links: tuple[str, ...] = ()
    # Files the setup command made or changed and the agent left alone:
    # left out too, as the setup's work (decision 84).
    setup: tuple[str, ...] = ()


class Clone:
    """A fresh clone in a temporary folder, which the agent works on."""

    def __init__(self, source: str, root: Path, base_branch: str, run_git: GitRunner = run_git):
        self.source = source  # what the user gave: owner/name, a URL or a folder
        self.root = root
        self.base_branch = base_branch  # the branch the clone started on
        self._run_git = run_git
        # With --setup: what the setup command changed in the clone.
        self.setup_writes: SetupWrites | None = None

    @classmethod
    def create(
        cls,
        source: str,
        timeout_seconds: int = CLONE_TIMEOUT_SECONDS,
        run_git: GitRunner = run_git,
    ) -> "Clone":
        """Clone `source` into a new temporary folder (decision 80).

        Raises RepoError, after removing the folder, if it cannot.
        """
        url = clone_url(source)
        # The one full spelling of the folder, never a Windows short form
        # (decision 70).
        root = Path(tempfile.mkdtemp(prefix="loopsmith-clone-")).resolve()
        args = [
            # No stored passwords and no sign-in window: an empty helper
            # switches off any that the machine's git settings name.
            "-c", "credential.helper=",
            "clone", "--quiet",
            "--depth", "1",  # the latest commit only, quick on a big repository
            # Byte for byte what is in the repository. Git for Windows would
            # otherwise turn \n into \r\n here, and the container's Linux git
            # would then see every file as changed.
            "--config", "core.autocrlf=false",
            url, str(root),
        ]  # fmt: skip
        try:
            code, output = run_git(args, None, timeout_seconds)
        except FileNotFoundError:
            remove_tree(root)
            raise RepoError("git is not installed, or `git` is not on the PATH.") from None
        except subprocess.TimeoutExpired:
            remove_tree(root)
            raise RepoError(
                f"Cloning {source} took longer than {timeout_seconds} seconds."
            ) from None
        if code != 0:
            remove_tree(root)
            raise RepoError(
                f"Could not clone {source}. Check the address; private repositories "
                f"cannot be cloned yet, because loopsmith does not sign in. git said: "
                f"{_last_lines(output)}"
            )
        clone = cls(source, root, base_branch="", run_git=run_git)
        try:
            clone.base_branch = clone._git("rev-parse", "--abbrev-ref", "HEAD")
            clone._add_local_excludes()
        except (RepoError, OSError):
            remove_tree(root)
            raise
        return clone

    def _run(self, *args: str) -> tuple[int, str]:
        try:
            return self._run_git(list(args), self.root, GIT_TIMEOUT_SECONDS)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RepoError(f"git {args[0]} did not work in {self.root}: {error}") from None

    def _git(self, *args: str) -> str:
        """Run one git command in the clone; RepoError if it fails."""
        code, output = self._run(*args)
        if code != 0:
            raise RepoError(f"git {args[0]} failed in {self.root}: {_last_lines(output)}")
        return output.strip()

    def _add_local_excludes(self) -> None:
        exclude = self.root / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write("\n# Added by loopsmith: never committed from this clone.\n")
            handle.write("\n".join(LOCAL_EXCLUDES) + "\n")

    def commit(self, branch: str, message: str) -> CommitResult | None:
        """Commit every change on a new branch (decision 79), except links
        (decision 81) and what the setup command left (decision 84).

        Returns None when nothing changed, and then no branch is made.
        """
        links = tuple(sorted(relative for relative, _, link in walk(self.root) if link))
        from_setup: tuple[str, ...] = ()
        if self.setup_writes is not None:
            from_setup = tuple(sorted(self.setup_writes.untouched(self.root)))
        self._add_all_except(links + from_setup)
        code, _ = self._run("diff", "--cached", "--quiet")
        if code == 0:
            return None  # exit code 0: nothing staged, nothing changed
        self._git("checkout", "--quiet", "-b", branch)
        self._git(
            "-c", f"user.name={AUTHOR_NAME}",
            "-c", f"user.email={AUTHOR_EMAIL}",
            # Never signed with the user's key: a signature would say the
            # user vouches for code they have not read.
            "-c", "commit.gpgsign=false",
            # --no-verify skips the user's own pre-commit and commit-msg
            # hooks, which are written for the user's commits, not these.
            "commit", "--quiet", "--no-verify", "-m", message,
        )  # fmt: skip
        commit = self._git("rev-parse", "--short", "HEAD")
        listed = self._git("show", "--name-status", "--format=", "HEAD")
        files = tuple(line.replace("\t", "  ", 1) for line in listed.splitlines() if line)
        return CommitResult(branch, commit, files, links, from_setup)

    def _add_all_except(self, paths: tuple[str, ...]) -> None:
        """`git add --all`, leaving out exactly these paths.

        A pathspec names the paths a git command works on. Each path left out
        gets one: "exclude" leaves it out, "literal" reads characters such as
        * as themselves, and "top" counts the path from the top of the clone.
        They reach git in a file, so no number of them can make the command
        line too long (decision 84). Paths git ignores are dropped first.
        """
        ignored = self._ignored(paths)
        paths = tuple(path for path in paths if path not in ignored)
        if not paths:
            self._git("add", "--all")
            return
        specs = [".", *(f":(top,exclude,literal){path}" for path in paths)]
        listing = self.root / ".git" / "loopsmith-pathspecs"
        listing.write_bytes("\0".join(specs).encode("utf-8") + b"\0")
        try:
            self._git("add", "--all", f"--pathspec-from-file={listing}", "--pathspec-file-nul")
        finally:
            listing.unlink(missing_ok=True)

    def _ignored(self, paths: tuple[str, ...]) -> set[str]:
        """Which of these paths the repository's ignore rules cover: its
        .gitignore files and .git/info/exclude.

        git never adds those anyway, and naming one in `git add`, even to
        leave it out, makes git refuse ("The following paths are ignored
        ... Use -f if you really want to add them"). Seen live on
        2026-12-12: `pip install -e .` wrote a *.egg-info folder that the
        repository ignores, and the commit failed.
        """
        if not paths:
            return set()
        # The paths go in on standard input and come back the same way,
        # each ended by a NUL character (-z): no length limit, and no
        # quoting of unusual names. Exit code 0: some are ignored; 1: none
        # are; anything else is an error.
        try:
            code, output = self._run_git(
                ["check-ignore", "--stdin", "-z"],
                self.root,
                GIT_TIMEOUT_SECONDS,
                "\0".join(paths) + "\0",
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RepoError(f"git check-ignore did not work in {self.root}: {error}") from None
        if code not in (0, 1):
            raise RepoError(f"git check-ignore failed in {self.root}: {_last_lines(output)}")
        return set(output.split("\0")) & set(paths)

    def changed_paths(self) -> list[str]:
        """Every path the last commit touched. --no-renames lists a moved
        file under its old path and its new one, so a file moved out of
        .github/workflows still counts as a change there."""
        listed = self._git("show", "--name-only", "--no-renames", "--format=", "HEAD")
        return [line for line in listed.splitlines() if line]

    def push(self, branch: str, extra_env: dict[str, str] | None = None) -> None:
        """Push the branch to the repository the clone came from, under the
        same name. Never forced: a branch of that name that already exists
        on GitHub makes the push fail instead of being replaced.

        `extra_env` carries the token for GitHub, so it never appears on
        the command line or in a file (decision 87). Raises RepoError.
        """
        refspec = f"refs/heads/{branch}:refs/heads/{branch}"
        args = ["-c", "credential.helper=", "push", "--quiet", "origin", refspec]
        try:
            code, output = self._run_git(
                args, self.root, PUSH_TIMEOUT_SECONDS, extra_env=extra_env
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RepoError(f"git push did not work: {error}") from None
        if code != 0:
            raise RepoError(f"git push failed: {_last_lines(output)}")

    def remove(self) -> None:
        remove_tree(self.root)
