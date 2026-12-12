"""Where the agent's commands run: on this machine, or in a sandbox."""

from loopsmith.sandbox.base import CommandResult, CommandTimedOut, Executor
from loopsmith.sandbox.docker import (
    SETUP_TIMEOUT_SECONDS,
    DockerExecutor,
    SandboxError,
    SetupError,
    current_user,
)
from loopsmith.sandbox.image import IMAGE_DESCRIPTION, SHIPPED_IMAGES, ensure_image
from loopsmith.sandbox.local import LocalExecutor
from loopsmith.sandbox.working_copy import SetupWrites, WorkingCopy, file_fingerprints

__all__ = [
    "WorkingCopy",
    "IMAGE_DESCRIPTION",
    "SETUP_TIMEOUT_SECONDS",
    "SHIPPED_IMAGES",
    "CommandResult",
    "CommandTimedOut",
    "DockerExecutor",
    "Executor",
    "LocalExecutor",
    "SandboxError",
    "SetupError",
    "SetupWrites",
    "current_user",
    "ensure_image",
    "file_fingerprints",
]
