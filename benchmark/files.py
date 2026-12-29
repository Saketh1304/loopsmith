"""Reading and copying a task's files the same way on every machine."""

from pathlib import Path
from typing import Iterator

from loopsmith.links import walk

# What Maven builds, at the top of a project. It is never part of a task,
# although it appears in one as soon as someone runs `mvn test` there.
BUILD_FOLDER = "target"


def files_under(folder: Path) -> Iterator[tuple[str, bytes]]:
    """Every file's path (relative, with "/") and content, in a fixed order.

    Links are left out, as everywhere in loopsmith (decision 81). Text files
    come with \\n line endings even when git turned them into \\r\\n on
    Windows, so the agent gets the same bytes on every machine. A file with
    a zero byte in it is not text, which is how git decides it too.
    """
    for relative, path, link in sorted(walk(folder)):
        if link or relative.startswith(f"{BUILD_FOLDER}/"):
            continue
        content = path.read_bytes()
        yield relative, content if b"\0" in content else content.replace(b"\r\n", b"\n")


def copy_files(source: Path, target: Path) -> None:
    """Copy the files of one folder over another, replacing those that are
    already there and leaving the rest."""
    for relative, content in files_under(source):
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
