"""Set-up shared by every test. pytest loads this file by itself.

It keeps each test away from loopsmith's real settings (decision 65).
Two problems made it necessary, both found on 2026-11-24:

- load_env_file() writes into os.environ directly, which pytest does not
  undo, so a key or model set in one test stayed set for every test
  after it. Results could then depend on the order tests run in.
- A test that runs main() made load_env_file() search for a settings
  file, which could find and load the user's real API key from
  ~/.loopsmith.env. Tests must never touch a real key.
"""

import errno
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from loopsmith import config


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    # autouse: this runs around every test without being asked for, like
    # @BeforeEach and @AfterEach in a JUnit base class.
    saved = os.environ.copy()
    for name in config.OWN_SETTINGS:
        os.environ.pop(name, None)  # every test starts with no key and no model

    # The search for a settings file finds nothing, so no real key can be
    # loaded. The tests of the search itself call find_env_file directly,
    # which this leaves alone.
    monkeypatch.setattr(config, "find_env_file", lambda start=None: None)

    yield  # the test runs here

    # Put the environment back exactly as it was, whatever the test changed,
    # through monkeypatch or straight into os.environ.
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def private_temp_folder(tmp_path_factory, monkeypatch):
    """Temporary files and folders go to a folder of this test's own, which
    pytest cleans up like tmp_path.

    Found on 2026-12-12: a test that ends with a kept working copy, as a
    real run does when its changes are not applied, left that copy in the
    real temporary folder after every test run. This is a separate folder,
    not tmp_path, because many tests use tmp_path as the project, and a
    copy must never be made inside the project it copies.
    """
    # tempfile.mkdtemp and mkstemp use this folder whenever no other is
    # given; monkeypatch puts the real setting back after the test.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("temp")))


class FakeClock:
    """A clock the test moves by hand, for the run's time limit (decision
    74). Like a fixed java.time.Clock in a Spring test: nothing really
    waits, so a 30-minute limit is tested in microseconds."""

    def __init__(self, start: float = 1_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def symlink():
    """Makes a symbolic link, like `ln -s target link`, or skips the test
    where this system does not allow them (Windows without Developer
    Mode). Returns a function: make(link, target)."""

    def make(link: Path, target: str) -> None:
        try:
            os.symlink(target, link, target_is_directory=(link.parent / target).is_dir())
        except OSError:
            pytest.skip("this system does not allow symbolic links")

    return make


@pytest.fixture
def unopenable(monkeypatch):
    """Makes the files and folders with the given names behave as Windows
    sees a link made inside the container (decision 81): their folder lists
    them, and looking at them with lstat works, but stat, which follows a
    link, fails with "The file cannot be accessed by the system". So every
    system can test what only Windows with Docker shows for real.

    Returns a function that takes a name, such as "python3"."""
    names = set()
    real_stat = Path.stat

    def stat(self, *, follow_symlinks=True):
        if follow_symlinks and self.name in names:
            raise OSError(errno.EINVAL, "The file cannot be accessed by the system", str(self))
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat)
    return names.add


@pytest.fixture(scope="session")
def source_repo(tmp_path_factory) -> Path:
    """A small git repository on disk for --repo to clone, so those tests
    never touch the network (decision 78). It has two commits, which shows
    whether a clone is shallow. Its files end lines with \\n only.

    Made once per test run (scope="session") and shared, because building it
    takes five git commands. Tests only ever clone it, never change it."""
    repo = tmp_path_factory.mktemp("source")

    def git(*args: str) -> None:
        subprocess.run(
            # Its own identity, and no signing or hooks from this machine's
            # git settings, so it works the same on every machine.
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )  # fmt: skip

    git("init", "--quiet", "-b", "main")
    (repo / "stats.py").write_bytes(b"def mean(xs):\n    return sum(xs) / len(xs)\n")
    git("add", "--all")
    git("commit", "--quiet", "--no-verify", "-m", "First")
    (repo / "README.md").write_bytes(b"# demo\n")
    git("add", "--all")
    git("commit", "--quiet", "--no-verify", "-m", "Second")
    return repo
