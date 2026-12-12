"""Working on a copy of the project, then applying the result (decisions
68 and 69).

With --sandbox the agent never touches the project folder. loopsmith
copies the project into a temporary folder, and the file tools and the
container both work there. At the end, loopsmith shows what changed and
asks before copying anything back. A command that deletes everything
deletes only the copy.

When the copy is made, loopsmith records a fingerprint (a SHA-256 hash) of
every file. Before a change is copied back, the project's file must still
match its fingerprint. If the user changed that file during the run, their
version is kept and the file is reported as a conflict instead of being
overwritten. This is optimistic locking, like a @Version column in JPA:
assume nobody else changes the file, and check before writing.
"""

import difflib
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loopsmith.links import walk
from loopsmith.secret_files import is_secrets_file

# The review shows each file's diff up to this many lines, and this many in
# all. The rest can be read in the copy itself.
MAX_DIFF_LINES_PER_FILE = 200
MAX_DIFF_LINES = 1_000


@dataclass(frozen=True)
class Changes:
    """What the agent changed in the copy, as paths relative to the project
    with "/" between folders on every system."""

    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    # Secrets files that appeared in the copy. They are never copied back.
    skipped: tuple[str, ...] = ()
    # Links, which point at paths inside the container; on Windows this
    # machine cannot even open one made there. Never copied back either
    # (decision 81).
    links: tuple[str, ...] = ()
    # Files the setup command made, changed or deleted, which the agent then
    # left as they were: the setup's work, not the agent's (decision 84).
    setup: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        return len(self.added) + len(self.modified) + len(self.deleted)


@dataclass(frozen=True)
class ApplyReport:
    applied: tuple[str, ...] = ()
    # Files the user changed in the project during the run: their version
    # was kept, and the agent's is still in the copy.
    conflicts: tuple[str, ...] = ()


class WorkingCopy:
    def __init__(self, project: Path, root: Path, fingerprints: dict[str, str]):
        self.project = project  # the real project folder
        self.root = root  # the copy the agent works on
        self._fingerprints = fingerprints  # relative path -> SHA-256 when copied
        # With --setup: what the setup command changed in the copy.
        self.setup_writes: SetupWrites | None = None

    @property
    def file_count(self) -> int:
        return len(self._fingerprints)

    @classmethod
    def create(cls, project: Path) -> "WorkingCopy":
        """Copy the project into a new temporary folder.

        Left out: tool folders (.git, .venv, node_modules...), secrets files,
        and symbolic links, which can point outside the project. The
        project's .git is mounted into the container separately, read-only.
        """
        project = project.resolve()
        # resolve() gives the one full spelling of the folder. Windows can
        # hand out the temporary folder in a short form such as
        # C:\Users\RUNNER~1\..., while code that resolves the path sees
        # C:\Users\runneradmin\...: two spellings of one folder, which CI
        # caught (decision 70).
        root = Path(tempfile.mkdtemp(prefix="loopsmith-copy-")).resolve()
        fingerprints = {}
        for relative, source, link in walk(project):
            if link or is_secrets_file(source):
                continue
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)  # copy2 keeps the file's times and permissions
            fingerprints[relative] = _fingerprint(target)
        return cls(project, root, fingerprints)

    def changes(self) -> Changes:
        """Compare the copy with the fingerprints taken when it was made."""
        from_setup = self.setup_writes.untouched(self.root) if self.setup_writes else set()
        added, modified, skipped, links = [], [], [], []
        seen = set()
        for relative, path, link in walk(self.root):
            # Seen even when left out, so a project file that the agent
            # replaced with a link is left alone, not deleted.
            seen.add(relative)
            if link:
                links.append(relative)
            elif relative in from_setup:
                continue
            elif is_secrets_file(path):
                skipped.append(relative)
            elif relative not in self._fingerprints:
                added.append(relative)
            elif _fingerprint(path) != self._fingerprints[relative]:
                modified.append(relative)
        # A file the setup command deleted, and nobody brought back, was not
        # deleted by the agent.
        deleted = [
            relative
            for relative in self._fingerprints
            if relative not in seen and relative not in from_setup
        ]
        return Changes(
            added=tuple(sorted(added)),
            modified=tuple(sorted(modified)),
            deleted=tuple(sorted(deleted)),
            skipped=tuple(sorted(skipped)),
            links=tuple(sorted(links)),
            setup=tuple(sorted(from_setup)),
        )

    def review(self, changes: Changes) -> str:
        """A list of the changes, then a diff of every changed or added file."""
        lines = [f"Changes made in the copy ({_summary(changes)}):"]
        for label, group in (
            ("changed", changes.modified),
            ("added", changes.added),
            ("deleted", changes.deleted),
        ):
            lines += [f"  {label:<8} {relative}" for relative in group]
        lines += [f"  not copied back (a secrets file): {relative}" for relative in changes.skipped]
        lines += [f"  not copied back (a link): {relative}" for relative in changes.links]
        if changes.setup:
            count = len(changes.setup)
            noun = "file" if count == 1 else "files"
            lines.append(f"  not copied back: {count} {noun} the setup command made or changed")

        diff = []
        for relative in changes.modified + changes.added:
            diff += self._diff(relative)
        if len(diff) > MAX_DIFF_LINES:
            omitted = len(diff) - MAX_DIFF_LINES
            diff = diff[:MAX_DIFF_LINES] + [
                f"[... {omitted:,} more diff lines. The full files are in {self.root}]"
            ]
        if diff:
            lines += ["", *diff]
        return "\n".join(lines)

    def apply(self, changes: Changes) -> ApplyReport:
        """Copy the changes back into the project, file by file.

        A changed or deleted file is only touched if the project's file
        still matches its fingerprint; an added file only if the project
        does not have one at that path yet. Anything else is a conflict,
        and the user's version stays.
        """
        applied, conflicts = [], []
        deleted = set(changes.deleted)
        for relative in changes.modified + changes.deleted:
            target = self.project / relative
            if _fingerprint_if_any(target) != self._fingerprints[relative]:
                conflicts.append(relative)
            elif relative in deleted:
                target.unlink()
                applied.append(relative)
            else:
                shutil.copy2(self.root / relative, target)
                applied.append(relative)
        for relative in changes.added:
            target = self.project / relative
            if target.exists():
                conflicts.append(relative)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.root / relative, target)
                applied.append(relative)
        return ApplyReport(applied=tuple(sorted(applied)), conflicts=tuple(sorted(conflicts)))

    def remove(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _diff(self, relative: str) -> list[str]:
        old = _text(self.project / relative) if relative in self._fingerprints else ""
        new = _text(self.root / relative)
        if old is None or new is None:
            return [f"--- {relative}: a binary file, not shown"]
        lines = list(
            difflib.unified_diff(
                old.splitlines(),
                new.splitlines(),
                f"a/{relative}",
                f"b/{relative}",
                lineterm="",
            )
        )
        if len(lines) > MAX_DIFF_LINES_PER_FILE:
            omitted = len(lines) - MAX_DIFF_LINES_PER_FILE
            lines = lines[:MAX_DIFF_LINES_PER_FILE] + [f"[... {omitted:,} more lines of this file]"]
        return lines


def file_fingerprints(root: Path) -> dict[str, str]:
    """A fingerprint of every ordinary file under `root`, by its path. Links
    and tool folders are left out, as everywhere else."""
    return {relative: _fingerprint(path) for relative, path, link in walk(root) if not link}


@dataclass(frozen=True)
class SetupWrites:
    """What the setup command changed in the work folder (decision 84): each
    changed path with its fingerprint after setup, or None where setup
    deleted the file.

    Such a file is the setup's work, not the agent's, like the *.egg-info
    folder `pip install -e .` writes. So the review and the commit leave it
    out, unless the agent changed it again afterwards. Used for the working
    copy and for the clone alike.
    """

    after: dict[str, str | None]

    @classmethod
    def between(cls, before: dict[str, str], after: dict[str, str]) -> "SetupWrites":
        """From the file fingerprints taken before and after setup. The `|`
        joins the two sets of paths, like Java's Set.addAll."""
        return cls(
            {
                path: after.get(path)
                for path in before.keys() | after.keys()
                if before.get(path) != after.get(path)
            }
        )

    def untouched(self, root: Path) -> set[str]:
        """The paths still exactly as setup left them."""
        return {
            path
            for path, fingerprint in self.after.items()
            if _fingerprint_now(root / path) == fingerprint
        }


def _fingerprint_now(path: Path) -> str | None:
    """The file's fingerprint, or None when it is gone or not an ordinary
    file. os.path.isfile, unlike Path.is_file, never raises, not even for a
    link Windows cannot open (decision 81)."""
    return _fingerprint(path) if os.path.isfile(path) else None


def _fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint_if_any(path: Path) -> str | None:
    return _fingerprint(path) if path.is_file() else None


def _text(path: Path) -> str | None:
    """The file as text, "" if it is missing, None if it is not text."""
    if not path.is_file():
        return ""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def _summary(changes: Changes) -> str:
    parts = [
        f"{len(group)} {label}"
        for label, group in (
            ("changed", changes.modified),
            ("added", changes.added),
            ("deleted", changes.deleted),
        )
        if group
    ]
    return ", ".join(parts) or "no changes"
