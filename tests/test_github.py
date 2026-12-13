"""Tests for --pr's GitHub side (decisions 86 to 88). No network: the HTTP
helper is replaced by a fake that records each request."""

import base64
import urllib.error

import pytest

from loopsmith.github import (
    GitHub,
    GitHubError,
    GitHubRepo,
    github_repo,
    pull_request_body,
    push_environment,
)
from loopsmith.llm.base import ModelError

DEMO = GitHubRepo("octo", "demo")


class FakeTransport:
    """Stands in for llm/http.py's send_json: records, then answers."""

    def __init__(self, status=201, reply=None, raises=None):
        self.status = status
        self.reply = {"html_url": "https://github.com/octo/demo/pull/7"} if reply is None else reply
        self.raises = raises
        self.requests: list[tuple[str, str, dict, dict | None]] = []

    def __call__(self, method, url, headers, body):
        self.requests.append((method, url, headers, body))
        if self.raises is not None:
            raise self.raises
        return self.status, self.reply


def open_demo(transport) -> str:
    return GitHub("secret-token", transport).open_draft_pull_request(
        DEMO, "loopsmith/fix-abc123", "main", "loopsmith: fix", "the body"
    )


# --- Which repositories --pr works on ---


@pytest.mark.parametrize(
    "source",
    [
        "octo/demo",
        "octo/demo.git",
        "https://github.com/octo/demo",
        "https://github.com/octo/demo.git",
        "https://github.com/octo/demo/",
    ],
)
def test_github_repositories_are_recognised(source):
    assert github_repo(source) == DEMO


@pytest.mark.parametrize(
    "source", ["https://gitlab.com/octo/demo.git", "git@github.com:octo/demo.git", "demo"]
)
def test_other_addresses_are_not_github_repositories(source):
    assert github_repo(source) is None


def test_a_local_folder_is_not_a_github_repository(tmp_path, monkeypatch):
    # As in clone_url, a folder by that name wins over the short form.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "octo" / "demo").mkdir(parents=True)

    assert github_repo("octo/demo") is None


# --- The token for git (decision 87) ---


def test_the_token_reaches_git_as_a_header_setting_in_the_environment():
    variables = push_environment("secret-token", {})

    assert variables["GIT_CONFIG_COUNT"] == "1"
    assert variables["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    scheme, credentials = variables["GIT_CONFIG_VALUE_0"].split(" basic ")
    assert scheme == "AUTHORIZATION:"
    assert base64.b64decode(credentials).decode() == "x-access-token:secret-token"
    assert "secret-token" not in "".join(variables.values())  # never in plain text


def test_git_settings_the_user_passes_the_same_way_are_kept():
    variables = push_environment("t", {"GIT_CONFIG_COUNT": "2"})

    assert variables["GIT_CONFIG_COUNT"] == "3"
    assert "GIT_CONFIG_KEY_2" in variables
    assert "GIT_CONFIG_KEY_0" not in variables  # the user's own, untouched


# --- Opening the pull request (decision 86) ---


def test_a_draft_pull_request_is_opened_and_its_address_returned():
    transport = FakeTransport()

    url = open_demo(transport)

    [(method, address, headers, body)] = transport.requests
    assert url == "https://github.com/octo/demo/pull/7"
    assert method == "POST"
    assert address == "https://api.github.com/repos/octo/demo/pulls"
    assert headers["Authorization"] == "Bearer secret-token"
    assert headers["Accept"] == "application/vnd.github+json"
    assert headers["User-Agent"] == "loopsmith"
    assert body == {
        "title": "loopsmith: fix",
        "head": "loopsmith/fix-abc123",
        "base": "main",
        "body": "the body",
        "draft": True,
    }


@pytest.mark.parametrize(
    ("status", "advice"),
    [
        (401, "the token is wrong or has expired"),
        (403, "the token may not open pull requests on octo/demo"),
        (404, "the token cannot see octo/demo"),
        (422, "a pull request for this branch may exist already"),
        (500, "GitHub could not open it"),
    ],
)
def test_each_refusal_is_explained_with_what_github_said(status, advice):
    transport = FakeTransport(status=status, reply={"message": "Nope"})

    with pytest.raises(GitHubError) as error_info:
        open_demo(transport)

    message = str(error_info.value)
    assert message.startswith(f"HTTP {status}: {advice}")
    assert message.endswith("GitHub said: Nope")


def test_githubs_detailed_errors_are_included():
    reply = {
        "message": "Validation Failed",
        "errors": [{"message": "A pull request already exists for octo:loopsmith/fix-abc123."}],
    }

    with pytest.raises(GitHubError, match="already exists for octo:loopsmith/fix-abc123"):
        open_demo(FakeTransport(status=422, reply=reply))


def test_no_network_is_a_clear_github_error():
    failure = ModelError("Could not reach the model server", retryable=True)
    failure.__cause__ = urllib.error.URLError("getaddrinfo failed")

    with pytest.raises(GitHubError, match="Could not reach GitHub: getaddrinfo failed"):
        open_demo(FakeTransport(raises=failure))


# --- Commenting on the issue (decision 90) ---


def test_a_comment_goes_to_the_issue():
    transport = FakeTransport(reply={"id": 1})

    GitHub("secret-token", transport).comment_on_issue(DEMO, 7, "Done.")

    [(method, address, headers, body)] = transport.requests
    assert method == "POST"
    assert address == "https://api.github.com/repos/octo/demo/issues/7/comments"
    assert headers["Authorization"] == "Bearer secret-token"
    assert body == {"body": "Done."}


def test_a_refused_comment_is_explained():
    transport = FakeTransport(status=403, reply={"message": "Resource not accessible"})

    with pytest.raises(GitHubError) as error_info:
        GitHub("t", transport).comment_on_issue(DEMO, 7, "Done.")

    assert str(error_info.value).startswith("HTTP 403: the token may not comment on issues on octo/demo")


# --- What the pull request says ---


def test_a_pull_request_for_an_issue_says_so_first():
    body = pull_request_body("Fix it", "finished", "", ("M  a.py",), issue=7)

    # GitHub links "#7" both ways; not "Fixes #7", which would close the
    # issue on merge whether or not the agent really fixed it.
    assert body.startswith("Asked for in #7.\n\n## Task")
    assert "Fixes" not in body


def test_the_description_says_what_was_asked_what_happened_and_who_wrote_it():
    body = pull_request_body(
        "Fix the median",
        "stopped after 8 steps. The agent may not have checked its work.",
        "Changed one line.",
        ("M  stats.py",),
        links=("env/bin/python3",),
        setup_files=("pkg.egg-info/PKG-INFO",),
        setup_command="pip install -e .",
    )

    assert "## Task\n\nFix the median" in body
    assert "may not have checked its work" in body
    assert "## The agent's summary\n\nChanged one line." in body
    assert "- `M  stats.py`" in body
    assert "1 links made in the sandbox: env/bin/python3" in body
    assert "1 files the setup command made or changed" in body
    assert "`pip install -e .` ran first, with the network on." in body
    assert body.rstrip().endswith("not yet reviewed by a person.")


def test_sections_with_nothing_to_say_are_left_out():
    body = pull_request_body("Fix it", "finished", "", ("M  a.py",))

    assert "## Left out" not in body
    assert "## Setup" not in body
    assert "## The agent's summary" not in body
