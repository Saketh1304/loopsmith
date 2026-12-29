# loopsmith

[![tests](https://github.com/Saketh1304/loopsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/Saketh1304/loopsmith/actions/workflows/ci.yml)

A coding agent built from scratch in Python, and the infrastructure to run
it safely: a Docker sandbox, a run budget, and a GitHub trigger that turns
a labelled issue into a draft pull request. No agent framework, and no
dependencies beyond the standard library.

Give it a task. It reads the code, runs the tests, edits files and keeps
going until the task is done. You choose where it works:

- **In your folder**, asking before every change and command.
- **In a sandbox** (`--sandbox`): on a copy of your project inside a
  locked-down Docker container with no network. At the end it shows you
  the changes and asks before applying them.
- **On a GitHub repository** (`--repo`, `--pr`): it clones the repository,
  installs its dependencies, does the task in the sandbox, commits on a new
  branch and opens a draft pull request. A GitHub Actions workflow can start
  this from a labelled issue.

## A real run

Issue #2 in
[loopsmith-playground](https://github.com/Saketh1304/loopsmith-playground)
says that durations like `90s` and `10m` fail to parse. Labelling the issue
`loopsmith` started this run on GitHub Actions (shortened slightly). The
lines starting with `..` and `->` are progress on stderr; the last line is
the agent's answer on stdout.

```
  .. time limit: 30 minutes; the run stops there and keeps the work so far
  .. cloning Saketh1304/loopsmith-playground (the latest commit only)
  .. building the sandbox image loopsmith-sandbox:f3579e53e69c: first time only, needs the network, takes a minute or two
  .. setup, with the network on (at most 10 minutes): pip install -e .
  .. setup finished in 3 seconds
  .. starting the sandbox container (loopsmith-sandbox:f3579e53e69c, no network)
  .. step 1: 1,409 tokens in, 55 out
  -> run_command(command='pytest')  [4345 chars]
  .. model call failed (HTTP 503); retrying in 22s (attempt 1; 7 min 8 s of overload waiting left)
  .. step 2: 2,998 tokens in, 71 out
  -> read_file(path='src/playground/durations.py')  [853 chars]
  -> read_file(path='tests/test_durations.py')  [641 chars]
  .. step 3: 3,639 tokens in, 738 out
  -> edit_file(old_text='PART = re.compile(r"(\\d)([hms])")', path='src/playground/durations.py', new_text='PART = re.compile(r"(\\d+)([hms])")')  [35 chars]
  .. step 4: 4,400 tokens in, 29 out
  -> run_command(command='pytest')  [400 chars]
  .. step 5: 4,545 tokens in, 46 out
  -> run_command(command='git diff')  [367 chars]
  .. step 6: 4,774 tokens in, 105 out
  tokens: 21,765 in (0 cached), 1,044 out; last request 4,774
  .. committed 1 changed file on branch loopsmith/durations-like-90s-and-10m-fail-to-parse-17fc7c (e1fd7cc)
       M  src/playground/durations.py
  .. not committed: 4 files the setup command made or changed
  .. pushed branch loopsmith/durations-like-90s-and-10m-fail-to-parse-17fc7c to Saketh1304/loopsmith-playground
  .. opened a draft pull request: https://github.com/Saketh1304/loopsmith-playground/pull/3
  .. commented on issue #2
Fixed `parse_duration` by updating the regular expression `PART` in `src/playground/durations.py` from `r"(\d)([hms])"` to `r"(\d+)([hms])"`. This allows multi-digit duration components (such as `90s` and `10m`) to be matched correctly rather than raising a `ValueError`.
```

The whole run took under four minutes. The agent ran the tests, read the
code and the test in one step, fixed the pattern, ran the tests again and
checked its diff. Google's servers were busy (HTTP 503), so loopsmith waited
and tried again. The result is
[draft pull request #3](https://github.com/Saketh1304/loopsmith-playground/pull/3)
and a comment on the issue that links to it.

## How it works

The model cannot run anything. It can only ask for a tool to be run. The
agent loop does the rest:

1. Send the conversation and the list of tools to the model.
2. If the model replies with text only, the task is done.
3. If it asks for tools (one or several in one reply), run them and add the
   results to the conversation.
4. Repeat, up to `--max-steps` model calls (20 by default).

| Tool | What it does | Needs approval |
|---|---|---|
| `list_files` | List a folder | No |
| `read_file` | Read a text file, whole or a range of lines | No |
| `edit_file` | Replace one exact piece of text in a file | Yes |
| `write_file` | Create or overwrite a file | Yes |
| `run_command` | Run a shell command | Yes |
| `delegate` | Hand a research question to a read-only sub-agent | No |
| `recall_output` | Get back command output that was trimmed from the history | No |

Approval fails closed: any answer other than `y` or `yes` is a no, and
with no terminal to ask on, nothing runs unless you passed `--yes`. A tool
that fails does not stop the run: its error goes back to the model, which
can try something else.

The model is Google Gemini, called over plain HTTP. The rest of the code
talks to a small provider-neutral interface, so another model could be
added behind it.

### Keeping the history small

Every step resends the whole conversation, so a long run gets slower and
more expensive with each step. loopsmith keeps the history under a token
budget (`--context-budget`, 30,000 by default):

- **Trimming.** When the next request would pass the budget, old tool output
  is replaced with a short note. The three newest tool results always stay.
- **Summaries.** If trimming is not enough, one extra model call summarises
  the oldest part of the conversation, and the summary replaces it. If that
  call fails, the run goes on without it.
- **Recall.** Trimmed command and sub-agent output is kept in memory, so the
  agent can fetch it back by number with `recall_output` instead of running
  the command again.
- **Sub-agents.** `delegate` gives a question to a read-only sub-agent with
  a fresh history (at most 10 steps). Only its answer, at most 4,000
  characters, comes back, so the files it read do not fill the main
  conversation.
- **Prompt caching.** Gemini caches the start of a request it has seen
  before. loopsmith only ever adds to the end of the history between trims,
  so that start stays the same, and loopsmith prints how many tokens came
  from the cache.

### Retries and the time limit

- A failed model call is retried with exponential backoff and random jitter
  (each wait about twice the last, so many clients do not retry at the same
  moment). If the server says how long to wait, loopsmith waits that long,
  up to 5 minutes; a longer wait means a daily quota is used up, and the
  run stops at once. A run may use 6 retries in all.
- `--time-limit MINUTES` gives the whole run a deadline. Commands get only
  the time that is left, no wait goes past the deadline, and a run that runs
  out of time stops like one that runs out of steps: the work so far is
  kept.
- In a run with a time limit, an overloaded model (HTTP 503 or a timeout) is
  waited out for up to a quarter of the limit, at most 10 minutes, in waits
  that double from 15 seconds up to 4 minutes.

## Safety

**In your folder:**

- Every file change and command is shown and needs a `y` before it runs:

  ```
  Edit file stats.py
  --- a/stats.py
  +++ b/stats.py
  @@ -16,7 +16,7 @@
       middle = len(ordered) // 2
       if len(ordered) % 2 == 1:
           return ordered[middle]
  -    return (ordered[middle] + ordered[middle + 1]) / 2
  +    return (ordered[middle - 1] + ordered[middle]) / 2
  Allow? [y/N]
  ```

- File tools cannot reach outside the folder loopsmith was started in.
  They refuse to read or change `.env` files, and to change anything in
  `.git`.
- Commands stop after 60 seconds (`--command-timeout` changes that), cannot
  read keyboard input, and do not receive the API key or the GitHub token.
- The prompt tells the agent that text in files and command output is
  information, not instructions, and to report any text that tries to give
  it orders (prompt injection).

An approved command still runs with your full permissions. Use `--sandbox`
for anything you would not run yourself, and never use `--yes` without it.

**With `--sandbox`**, commands run in a Docker container that has:

- no network (unless you add `--sandbox-network`);
- at most 2 GB of memory with no swap, 2 CPUs and 512 processes;
- no Linux capabilities and no way to gain privileges;
- a read-only image, with a 512 MB `/tmp` in memory;
- your `.env` files hidden and the `.git` folder read-only.

A command that times out removes the whole container, so nothing it started
keeps running; the next command gets a fresh one. The agent works on a copy
of your project. At the end loopsmith shows what changed and asks
`Apply these changes to your project? [y/N]`. A file you edited yourself
during the run is not overwritten: your version is kept and the agent's
stays in the copy.

**With `--repo` and `--pr`:**

- The GitHub token stays outside the sandbox. It is used only by loopsmith
  itself, to push the branch and call GitHub's API.
- The branch push is never forced, and the pull request is a draft.
- A change to `.github/workflows` is never pushed, because a workflow file
  could run with the repository's secrets.
- `--setup` runs the project's own install command in a separate container
  with the network on. The agent's container never has the network.

Known limits: a process the agent starts in the background keeps running
until the run ends, and a loopsmith that is killed can leave a container, a
volume or a copy behind. With `--sandbox` on a local folder, credentials
stored in `.git/config` can be read (a fresh clone from `--repo` has none).

## Setup

You need Python 3.11 or newer and git. For `--sandbox` and `--repo` you
also need Docker (Docker Desktop on Windows and Mac).

**1. Get the code**

```
git clone https://github.com/Saketh1304/loopsmith.git
cd loopsmith
```

**2. Create a virtual environment and install**

Mac or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**3. Add your keys**

Create a free Gemini API key at https://aistudio.google.com. Copy
`.env.example` to a new file called `.env` and put the key after
`GEMINI_API_KEY=`. The `.env` file is ignored by git.

For `--pr`, also set `GITHUB_TOKEN` to a
[fine-grained token](https://github.com/settings/personal-access-tokens)
for only the repositories you want loopsmith to work on, with
**Contents** and **Pull requests** set to "Read and write".

To use loopsmith in any folder, put the same lines in a file called
`.loopsmith.env` in your home folder.

**4. Check that it works**

```
pytest
loopsmith "What does this project do?"
```

If you get a "model not found" error, run `loopsmith --list-models` and set
`GEMINI_MODEL` in `.env` to one of the names it prints.

The first `--sandbox` run builds loopsmith's Docker image, which needs the
network and takes a minute or two. Later runs reuse it.

## Usage

```
loopsmith "task"                      # asks before every change and command
loopsmith "task" --sandbox            # works on a copy in a container, then asks to apply
loopsmith "task" --sandbox --yes --time-limit 30
loopsmith "task" --repo owner/name --setup "pip install -e ." --yes --time-limit 30
loopsmith "task" --repo owner/name --yes --pr --issue 7
loopsmith --list-models
```

The answer goes to stdout and the progress to stderr, both in UTF-8, so
`loopsmith "task" > answer.txt` saves only the answer. Windows PowerShell 5.1
reads a program's output in an older encoding; to save characters such as
`é` there, run `[Console]::OutputEncoding = [Text.Encoding]::UTF8` first.

| Option | What it does |
|---|---|
| `--yes`, `-y` | Approve every change and command without asking |
| `--max-steps N` | Stop after N model calls (default 20) |
| `--time-limit MINUTES` | Stop after this many minutes, keeping the work so far (no limit by default) |
| `--command-timeout SECONDS` | Stop a single command after this long (default 60) |
| `--context-budget TOKENS` | Trim and summarise the history once a request passes this size (default 30,000; 0 turns it off) |
| `--sandbox` | Run commands in a Docker container that sees only a copy of the project |
| `--sandbox-image IMAGE` | `python` (the default: Python 3.12, pytest, git), `java` (Java 21, Maven 3.9, git), or any Docker image by name |
| `--sandbox-network` | Let sandbox commands use the network |
| `--setup COMMAND` | Run this first, in its own container with the network on, to install dependencies (at most 10 minutes) |
| `--repo SOURCE` | Clone this repository (`owner/name` on GitHub, a URL or a local folder), work on the clone and commit on a new branch (implies `--sandbox`) |
| `--pr` | With `--repo` on GitHub: push the branch and open a draft pull request (needs `GITHUB_TOKEN`) |
| `--issue N` | With `--pr`: the issue that asked for the run; the pull request mentions it, and loopsmith comments on it |
| `--report FILE` | When the run ends, however it ends, write how it went to a new JSON file, for other programs to read |
| `--list-models` | Show the models your API key can use |

The `java` image downloads about 245 MB the first time.

## Try it on a real bug

```
cd examples/buggy_stats
pytest
loopsmith "The tests are failing. Find the bug and fix it."
```

Run `git restore .` in that folder to put the bug back.

## Run it from a GitHub issue

[`examples/github-actions/loopsmith.yml`](examples/github-actions/loopsmith.yml)
is a workflow you copy into your own repository. When someone labels an
issue `loopsmith`, it runs loopsmith with the issue's title and text as the
task and answers with a draft pull request and a comment on the issue.

1. Copy the file to `.github/workflows/loopsmith.yml` in your repository.
2. Add a repository secret `GEMINI_API_KEY` (Settings > Secrets and
   variables > Actions).
3. Turn on Settings > Actions > General > "Allow GitHub Actions to create
   and approve pull requests".
4. Create a label named `loopsmith` and put it on an issue.

Optional repository variables: `LOOPSMITH_SETUP` (such as
`pip install -e .`), `LOOPSMITH_IMAGE` (`python` or `java`),
`LOOPSMITH_TIME_LIMIT` (minutes, 30 by default) and `LOOPSMITH_MODEL`.

Only people with triage or write access can add labels, so only they can
start a run. The issue's text reaches the shell only through environment
variables, so a crafted title cannot run as a command. A pull request opened
with the workflow's own token does not start your other workflows, such as
CI: push a commit to the branch to run them.

## Tests

```
pytest
```

The tests never touch the network or a real API key. They use a fake model,
injected fakes for Docker and the GitHub API, a clock moved by hand, and
small local git repositories. CI runs them on Ubuntu and Windows with
Python 3.11 and 3.13.

A separate set runs against real Docker (Docker must be running):

```
LOOPSMITH_DOCKER_TESTS=1 pytest tests/test_docker_live.py
```

In PowerShell: `$env:LOOPSMITH_DOCKER_TESTS = "1"; pytest tests/test_docker_live.py`.
CI runs these in a job of their own.

## Project layout

```
src/loopsmith/
  agent.py         the agent loop and approval
  cli.py           command-line entry point and progress output
  config.py        settings: API key, model, GitHub token
  budget.py        the run's deadline and retry allowance
  context.py       trimming and summarising the history
  subagent.py      the read-only sub-agent behind `delegate`
  repo.py          cloning, committing and pushing with git
  github.py        pull requests and issue comments over GitHub's API
  report.py        the JSON report behind `--report`
  llm/             the model layer: neutral types, Gemini client, retries
  tools/           the actions the agent can take
  sandbox/         where commands run: this machine or a Docker container,
                   the images, and the working copy that is reviewed at the end
tests/             automated tests
benchmark/         Spring Boot tasks scored with hidden tests (in progress)
examples/
  buggy_stats/     a small buggy project to try the agent on
  github-actions/  the workflow that starts a run from a labelled issue
```
