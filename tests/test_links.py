"""Tests for telling links apart and walking a folder (decision 81).

The `symlink` fixture makes real symbolic links where the system allows
them; `unopenable` makes a plain file look the way Windows sees a link made
inside the container. Both live in conftest.py.
"""

from loopsmith.links import cannot_open, is_link, walk


def found(root):
    return sorted((relative, link) for relative, _, link in walk(root))


def test_an_ordinary_file_is_not_a_link(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\n")

    assert not cannot_open(tmp_path / "a.py")
    assert not is_link(tmp_path / "a.py")


def test_a_missing_path_is_neither(tmp_path):
    assert not cannot_open(tmp_path / "missing.py")
    assert not is_link(tmp_path / "missing.py")


def test_a_symbolic_link_is_a_link(tmp_path, symlink):
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    symlink(tmp_path / "link.py", "a.py")

    assert is_link(tmp_path / "link.py")
    assert not cannot_open(tmp_path / "link.py")  # its target is there


def test_an_entry_this_machine_cannot_open_counts_as_a_link(tmp_path, unopenable):
    (tmp_path / "python3").write_bytes(b"x = 1\n")
    unopenable("python3")

    assert cannot_open(tmp_path / "python3")
    assert is_link(tmp_path / "python3")


def test_walk_gives_every_file_with_its_path_and_skips_tool_folders(tmp_path):
    for relative in ("src/pkg/a.py", "top.txt", ".git/config", "node_modules/lib/index.js"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x\n")

    assert found(tmp_path) == [("src/pkg/a.py", False), ("top.txt", False)]


def test_walk_reports_links_and_never_goes_into_a_linked_folder(tmp_path, symlink):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.py").write_bytes(b"x\n")
    symlink(tmp_path / "file-link.py", "real/a.py")
    symlink(tmp_path / "folder-link", "real")

    assert found(tmp_path) == [("file-link.py", True), ("folder-link", True), ("real/a.py", False)]


def test_walk_reports_what_this_machine_cannot_open_as_links(tmp_path, unopenable):
    # What `python -m venv env` leaves on Windows: links that cannot be
    # opened (bin/python3, the folder lib64) next to ordinary files.
    (tmp_path / "env" / "bin").mkdir(parents=True)
    (tmp_path / "env" / "bin" / "python3").write_bytes(b"x\n")
    (tmp_path / "env" / "lib64").mkdir()
    (tmp_path / "env" / "lib64" / "inside.py").write_bytes(b"x\n")
    (tmp_path / "env" / "pyvenv.cfg").write_bytes(b"home = /usr/local/bin\n")
    unopenable("python3")
    unopenable("lib64")

    assert found(tmp_path) == [
        ("env/bin/python3", True),
        ("env/lib64", True),  # reported once; nothing inside it is listed
        ("env/pyvenv.cfg", False),
    ]
