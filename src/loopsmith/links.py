"""Links, and what a link made inside the container becomes on Windows
(decision 81).

Linux tools make symbolic links freely: `python -m venv` makes a few, and
so does `npm install`. A symbolic link is an entry that points at another
path, like a shortcut.

On Linux and macOS, a link made inside the container shows up in the work
folder as an ordinary symbolic link. On Windows, Docker Desktop keeps it as
a special entry that Windows itself cannot open: checking whether it is a
file, reading it, copying it or adding it to git fails with "The file
cannot be accessed by the system" (WinError 1920), and Python does not
even report it as a link. Only deleting it works.

Either way, a link is not part of the agent's result: it points at paths
inside the container, which mean nothing outside it. So the review, the
apply and the commit leave links out and name them.

Shared by the file tools, the working copy and the clone, like
secret_files.py.
"""

import os
from pathlib import Path
from typing import Iterator

from loopsmith.secret_files import SKIPPED_FOLDERS


def cannot_open(path: Path) -> bool:
    """True for an entry that its folder lists but this machine cannot
    open, which is how Windows sees a link made inside the container.
    False for a path that does not exist at all."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def is_link(path: Path) -> bool:
    """A symbolic link, or an entry this machine cannot open."""
    return path.is_symlink() or cannot_open(path)


def walk(root: Path) -> Iterator[tuple[str, Path, bool]]:
    """Every file and link under `root`, skipping tool folders (.git, .venv,
    node_modules...): its path relative to `root` with "/" between folders,
    its full path, and whether it is a link.

    A link to a folder is reported like a file and never gone into. A
    function with `yield` is a generator: it hands out one item at a time,
    like a Java Iterator.
    """
    for folder, subfolders, files in os.walk(root):
        here = Path(folder)
        kept = []
        for name in subfolders:
            if name in SKIPPED_FOLDERS:
                continue
            if is_link(here / name):
                yield (here / name).relative_to(root).as_posix(), here / name, True
            else:
                kept.append(name)
        # Changing the list in place tells os.walk which folders to go into.
        subfolders[:] = kept
        for name in files:
            if name not in SKIPPED_FOLDERS:
                path = here / name
                yield path.relative_to(root).as_posix(), path, is_link(path)
