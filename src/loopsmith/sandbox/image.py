"""loopsmith's own sandbox images, built from Dockerfiles that ship inside
the package, the first time each is needed (decisions 66, 67 and 85).

`docker run` downloads a missing image from Docker Hub by itself, but these
images exist nowhere online: they have to be built on this machine.
Building needs the network once; every sandbox run after that starts
offline. There are two: Python, the default, and Java, asked for with
`--sandbox-image java`.
"""

import hashlib
import subprocess
import tempfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

from loopsmith.sandbox.docker import (
    DOCKER_MISSING_MESSAGE,
    LABEL,
    ProcessRunner,
    SandboxError,
    run_process,
)

@dataclass(frozen=True)
class ShippedImage:
    """One of loopsmith's own images."""

    name: str  # what --sandbox-image calls it
    dockerfile: str  # the file shipped in loopsmith.sandbox
    repository: str  # the image's name, before the tag
    description: str  # told to the model, so it knows what it can run


PYTHON_IMAGE = ShippedImage(
    "python", "python.Dockerfile", "loopsmith-sandbox", "Python 3.12 with pytest and git"
)
JAVA_IMAGE = ShippedImage(
    "java",
    "java.Dockerfile",
    "loopsmith-sandbox-java",
    "Eclipse Temurin Java 21 with Maven 3.9 and git",
)
SHIPPED_IMAGES = {image.name: image for image in (PYTHON_IMAGE, JAVA_IMAGE)}

# The default image's details, by their earlier names.
DOCKERFILE = PYTHON_IMAGE.dockerfile
IMAGE_NAME = PYTHON_IMAGE.repository
IMAGE_DESCRIPTION = PYTHON_IMAGE.description

CHECK_TIMEOUT_SECONDS = 60
# The first build downloads the base image and the packages.
BUILD_TIMEOUT_SECONDS = 600

# When a build fails, the end of Docker's output is shown: that is where
# the error is.
ERROR_TAIL_CHARS = 1_500

# Called with the image's tag just before a build starts, so the user
# knows why this run is slow.
BuildObserver = Callable[[str], None]


def dockerfile_text(image: ShippedImage = PYTHON_IMAGE) -> str:
    """The image's Dockerfile, which ships inside the package.

    importlib.resources finds a file that belongs to a package wherever the
    package is installed, a bit like getResourceAsStream in Java.
    """
    files = resources.files("loopsmith.sandbox")
    return files.joinpath(image.dockerfile).read_text(encoding="utf-8")


def image_tag(dockerfile: str, repository: str = IMAGE_NAME) -> str:
    """The image's name plus a fingerprint of its Dockerfile.

    Any change to the Dockerfile gives a new tag, so the next run builds a
    fresh image instead of using a stale one. Line endings are evened out
    first: a Windows checkout has "\\r\\n" where a Linux one has "\\n", and
    both must give the same tag.
    """
    fingerprint = hashlib.sha256(_with_unix_line_endings(dockerfile).encode("utf-8"))
    return f"{repository}:{fingerprint.hexdigest()[:12]}"


def ensure_image(
    run_process: ProcessRunner = run_process,
    on_build: BuildObserver | None = None,
    image: ShippedImage = PYTHON_IMAGE,
) -> str:
    """Make sure one of loopsmith's images exists on this machine, building
    it if not.

    Returns the image's tag. Raises SandboxError if Docker cannot check or
    build it.
    """
    dockerfile = dockerfile_text(image)
    tag = image_tag(dockerfile, image.repository)
    try:
        code, _ = run_process(["docker", "image", "inspect", tag], CHECK_TIMEOUT_SECONDS)
        if code == 0:
            return tag  # built on an earlier run
        if on_build is not None:
            on_build(tag)
        # A folder holding only the Dockerfile: Docker sends the whole folder
        # to its build, and nothing else is needed for this one.
        with tempfile.TemporaryDirectory(prefix="loopsmith-image-") as folder:
            (Path(folder) / "Dockerfile").write_bytes(
                _with_unix_line_endings(dockerfile).encode("utf-8")
            )
            code, output = run_process(
                ["docker", "build", "--tag", tag, "--label", LABEL, folder],
                BUILD_TIMEOUT_SECONDS,
            )
    except FileNotFoundError:
        raise SandboxError(DOCKER_MISSING_MESSAGE) from None
    except subprocess.TimeoutExpired:
        raise SandboxError(
            "Docker did not finish preparing the sandbox image in time. Check "
            "that Docker Desktop is running and that this machine has a network "
            "connection (needed for the first build only), then try again."
        ) from None
    if code != 0:
        raise SandboxError(
            "Docker could not build the sandbox image. The first build needs a "
            f"network connection. The end of Docker's output:\n{_tail(output)}"
        )
    return tag


def _with_unix_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n")


def _tail(output: str) -> str:
    output = output.strip()
    if len(output) <= ERROR_TAIL_CHARS:
        return output
    return "[...]\n" + output[-ERROR_TAIL_CHARS:]
