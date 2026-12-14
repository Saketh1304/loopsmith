"""Checks on the example GitHub Actions workflow (decisions 89 and 90).

The standard library has no YAML reader, so these read the file as text.
They guard what matters if the file is edited: what starts a run, what the
workflow may do, that the issue's text never reaches the shell as code,
and that every flag it passes still exists in loopsmith.
"""

import re
from pathlib import Path

from loopsmith.cli import build_parser

WORKFLOW = Path(__file__).parents[1] / "examples" / "github-actions" / "loopsmith.yml"


def workflow_text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def run_blocks(text: str) -> list[str]:
    """The shell script of every `run:` step: a one-line `run: ...`, or the
    lines indented under `run: |`."""
    blocks, lines = [], text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)(?:- )?run:\s*(.*)$", line)
        if match is None:
            continue
        indent, rest = len(match.group(1)), match.group(2)
        if rest not in ("|", ">"):
            blocks.append(rest)
            continue
        body = []
        for following in lines[index + 1 :]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            body.append(following)
        blocks.append("\n".join(body))
    return blocks


def test_a_labelled_issue_starts_it_and_only_the_loopsmith_label():
    text = workflow_text()

    assert "on:\n  issues:\n    types: [labeled]" in text
    assert "if: github.event.label.name == 'loopsmith'" in text


def test_it_may_write_code_pull_requests_and_issue_comments_and_nothing_more():
    text = workflow_text()

    assert "permissions:\n  contents: write\n  pull-requests: write\n  issues: write\n" in text
    assert "actions:" not in text.split("permissions:")[1].split("\n\n")[0]


def test_the_issue_text_reaches_the_shell_only_through_the_environment():
    # GitHub's advice against script injection: ${{ }} inside `run:` is
    # pasted into the script before the shell sees it.
    text = workflow_text()
    blocks = run_blocks(text)

    assert len(blocks) == 2  # installing loopsmith, then running it
    for block in blocks:
        assert "${{" not in block
    for expression in ("github.event.issue.title", "github.event.issue.body"):
        [line] = [line for line in text.splitlines() if expression in line]
        assert re.match(r"^\s+ISSUE_(TITLE|BODY): \$\{\{ " + re.escape(expression), line)


def test_every_flag_it_passes_exists_in_loopsmith():
    known = {option for action in build_parser()._actions for option in action.option_strings}
    [script] = [block for block in run_blocks(workflow_text()) if "loopsmith " in block]

    used = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", script))

    assert {"--repo", "--pr", "--issue", "--yes", "--time-limit", "--setup"} <= used
    assert used <= known


def test_one_run_per_issue_at_a_time():
    text = workflow_text()

    assert "group: loopsmith-issue-${{ github.event.issue.number }}" in text
    assert "cancel-in-progress: false" in text


def test_the_model_can_be_chosen_with_a_repository_variable():
    # So a less busy model can be tried without changing code (decision 91).
    assert "GEMINI_MODEL: ${{ vars.LOOPSMITH_MODEL }}" in workflow_text()
