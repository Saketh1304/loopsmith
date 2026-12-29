"""The image the tasks run in: Java, Maven and every library a task may use,
built on loopsmith's own Java image the first time it is needed (decision 96).
"""

import hashlib
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from benchmark.files import copy_files, files_under
from loopsmith.sandbox import SHIPPED_IMAGES, SandboxError, ensure_image
from loopsmith.sandbox.docker import LABEL, ProcessRunner, run_process

SPRING_FOLDER = Path(__file__).resolve().parent / "spring"

# The agent is told the image's name, so it does not say "benchmark": a model
# that knows it is being tested may not work the way it does for a user.
IMAGE_NAME = "loopsmith-spring"

# The build downloads about 90 MB from Maven Central and runs Maven once.
BUILD_TIMEOUT_SECONDS = 900
ERROR_TAIL_CHARS = 3_000


def spring_image_tag(base: str, folder: Path = SPRING_FOLDER) -> str:
    """The image's name plus a fingerprint of the Java image it stands on and
    of every file in benchmark/spring, as with loopsmith's own images
    (decision 67): change a library, and the next run builds a new image."""
    fingerprint = hashlib.sha256(base.encode("utf-8"))
    for relative, content in files_under(folder):
        fingerprint.update(relative.encode("utf-8") + b"\0" + content + b"\0")
    return f"{IMAGE_NAME}:{fingerprint.hexdigest()[:12]}"


def ensure_spring_image(
    say: Callable[[str], None],
    run_process: ProcessRunner = run_process,
) -> str:
    """Make sure the image exists, building it if not, and return its tag.
    Raises SandboxError if Docker cannot check or build it."""

    def on_build(tag: str) -> None:
        say(f"building the image {tag}: first time only, needs the network")

    base = ensure_image(run_process, on_build, SHIPPED_IMAGES["java"])
    tag = spring_image_tag(base)
    code, _ = run_process(["docker", "image", "inspect", tag], 60)
    if code == 0:
        return tag
    on_build(tag)
    with tempfile.TemporaryDirectory(prefix="loopsmith-image-") as folder:
        copy_files(SPRING_FOLDER, Path(folder))
        try:
            code, output = run_process(
                ["docker", "build", "--tag", tag, "--label", LABEL,
                 "--build-arg", f"BASE={base}", folder],
                BUILD_TIMEOUT_SECONDS,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            raise SandboxError("Docker did not finish building the image in time.") from None
    if code != 0:
        raise SandboxError(
            "Docker could not build the image. The end of its output:\n"
            + output[-ERROR_TAIL_CHARS:]
        )
    return tag
