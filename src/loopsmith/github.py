"""Opening a draft pull request on GitHub (phase 4, step 4; decisions 86
to 88).

With --pr, after the commit, loopsmith pushes the new branch to the
repository it cloned and opens a draft pull request through GitHub's REST
API. Both happen on this machine after the container has stopped: the
token never enters the sandbox (decision 48). The request goes through the
same small standard-library HTTP helper as the model's, so loopsmith still
needs no packages, and tests replace it with a fake.

Only repositories the token may write to work: the user's own, for now.
"""

import base64
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from loopsmith.llm.base import ModelError
from loopsmith.llm.http import Transport, send_json

API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"

# "owner/name", or the repository's web or clone address.
SHORT_FORM = re.compile(r"^([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)$")
ADDRESS = re.compile(r"^https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?/?$")


class GitHubError(Exception):
    """GitHub refused or could not be reached; the message says what to do."""


@dataclass(frozen=True)
class GitHubRepo:
    owner: str
    name: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"


def github_repo(source: str) -> GitHubRepo | None:
    """The GitHub repository `--repo` names, or None for anything else: a
    local folder (which wins, as in clone_url), another host, ssh."""
    if Path(source).is_dir():
        return None
    match = SHORT_FORM.match(source) or ADDRESS.match(source)
    if match is None:
        return None
    return GitHubRepo(match.group(1), match.group(2).removesuffix(".git"))


def push_environment(token: str, environment: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Environment variables that make git send the token to github.com.

    git reads settings from GIT_CONFIG_COUNT, GIT_CONFIG_KEY_n and
    GIT_CONFIG_VALUE_n, as if they were in a config file. This one adds an
    Authorization header to every request to github.com, the way GitHub's
    own checkout action does. Unlike a token in the address or on the
    command line, it shows up in no process list, file or error message
    (decision 87). Settings the user already passes this way are kept.
    """
    taken = int(environment.get("GIT_CONFIG_COUNT", "0") or "0")
    credentials = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    return {
        "GIT_CONFIG_COUNT": str(taken + 1),
        f"GIT_CONFIG_KEY_{taken}": "http.https://github.com/.extraheader",
        f"GIT_CONFIG_VALUE_{taken}": f"AUTHORIZATION: basic {credentials}",
    }


class GitHub:
    """The one GitHub call loopsmith makes: open a draft pull request."""

    def __init__(self, token: str, transport: Transport = send_json):
        self._token = token
        self._transport = transport

    def open_draft_pull_request(
        self, repo: GitHubRepo, head: str, base: str, title: str, body: str
    ) -> str:
        """Open it and return its web address. Always a draft, so a person
        has to look at it before it can be merged (decision 86)."""
        url = f"{API_ROOT}/repos/{repo.owner}/{repo.name}/pulls"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "loopsmith",  # GitHub refuses requests without one
        }
        request = {"title": title, "head": head, "base": base, "body": body, "draft": True}
        try:
            status, reply = self._transport("POST", url, headers, request)
        except ModelError as error:  # the helper's "could not reach" error
            reason = getattr(error.__cause__, "reason", error.__cause__)
            raise GitHubError(f"Could not reach GitHub: {reason}") from None
        if status == 201:
            return str(reply.get("html_url", ""))
        raise GitHubError(_explain(status, reply, repo))


def _explain(status: int, reply: dict, repo: GitHubRepo) -> str:
    said = str(reply.get("message", "")).strip()
    details = "; ".join(
        str(item.get("message") or item.get("code") or item)
        for item in reply.get("errors", [])
        if isinstance(item, dict)
    )
    if details:
        said = f"{said} ({details})"
    if status == 401:
        advice = "the token is wrong or has expired; make a new one"
    elif status == 403:
        advice = f"the token may not open pull requests on {repo.full_name}"
    elif status == 404:
        advice = f"the token cannot see {repo.full_name}; allow it that repository"
    elif status == 422:
        advice = "a pull request for this branch may exist already"
    else:
        advice = "GitHub could not open it"
    return f"HTTP {status}: {advice}. GitHub said: {said or '(nothing)'}"


def pull_request_body(
    task: str,
    ending: str,
    summary: str,
    files: tuple[str, ...],
    links: tuple[str, ...] = (),
    setup_files: tuple[str, ...] = (),
    setup_command: str | None = None,
) -> str:
    """What the pull request says: what was asked, how the run went, what
    changed, what was left out, and that no person has reviewed it yet. In
    Markdown, which GitHub shows formatted."""
    parts = [
        "## Task",
        task.strip(),
        "## How the run ended",
        ending,
    ]
    if summary.strip():
        parts += ["## The agent's summary", summary.strip()]
    parts += ["## Changed files", "\n".join(f"- `{line}`" for line in files)]
    left_out = []
    if links:
        left_out.append(f"{len(links)} links made in the sandbox: " + ", ".join(links))
    if setup_files:
        left_out.append(f"{len(setup_files)} files the setup command made or changed")
    if left_out:
        parts += ["## Left out", "\n".join(f"- {line}" for line in left_out)]
    if setup_command:
        parts += ["## Setup", f"`{setup_command}` ran first, with the network on."]
    parts.append(
        "---\nWritten by loopsmith, a coding agent, and not yet reviewed by a person."
    )
    return "\n\n".join(parts) + "\n"
