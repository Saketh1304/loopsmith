"""`python -m benchmark`: check the tasks, or run loopsmith on them."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from benchmark.runner import Settings, run_benchmark, summary
from benchmark.scoring import check_task, docker_sandbox
from benchmark.spring_image import ensure_spring_image
from benchmark.tasks import TaskError, load_tasks
from loopsmith.cli import use_utf8
from loopsmith.sandbox import SandboxError

RESULTS_FOLDER = Path(__file__).resolve().parent / "results"


def say(text: str) -> None:
    print(text, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmark", description="loopsmith's benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser(
        "check",
        help="prove that each task's hidden tests fail before the reference fix and pass "
        "after it; uses Docker, but no model",
    )
    check.add_argument("tasks", nargs="*", help="which tasks (all of them if none is named)")

    run = commands.add_parser("run", help="run loopsmith on the tasks and score it; costs model calls")
    run.add_argument("tasks", nargs="*", help="which tasks (all of them if none is named)")
    run.add_argument(
        "--model",
        required=True,
        help="the Gemini model to test, by its real name: results are only worth "
        "something if they say which model they are about",
    )
    run.add_argument("--tries", type=int, default=Settings.tries, help="runs per task (default %(default)s)")
    run.add_argument("--max-steps", type=int, default=Settings.max_steps, help="(default %(default)s)")
    run.add_argument("--time-limit", type=int, default=Settings.time_limit, help="minutes (default %(default)s)")
    run.add_argument(
        "--context-budget",
        type=int,
        help="passed on to loopsmith; 0 runs without trimming and summaries, to compare",
    )
    run.add_argument("-y", "--yes", action="store_true", help="start without asking")
    return parser


def check(names: list[str]) -> int:
    tasks = load_tasks(names)
    sandbox = docker_sandbox(ensure_spring_image(say))
    wrong = 0
    for task in tasks:
        say(f"{task.name} ...")
        try:
            expected = check_task(task, sandbox)
        except TaskError as error:
            wrong += 1
            say(f"  wrong: {error}")
            continue
        task.save_expected(expected)
        say(
            f"  right. Tests that start passing with the fix: {len(expected.starts_passing)}; "
            f"that pass before and after: {len(expected.keeps_passing)}"
        )
    say(f"{len(tasks) - wrong} of {len(tasks)} tasks are right")
    return 1 if wrong else 0


def confirmed(runs: int, model: str) -> bool:
    """Ask before spending money. With no terminal to ask on, the answer is
    no, as for loopsmith's own approvals (decision 23)."""
    if not sys.stdin.isatty():
        say("Not started: no terminal to ask on. Use --yes to start without asking.")
        return False
    answer = input(f"This starts loopsmith {runs} times with {model}, on your key. Start? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


def run(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    for task in tasks:
        task.expected()  # before asking and before Docker: a quick no
    if not args.yes and not confirmed(len(tasks) * args.tries, args.model):
        return 1
    image = ensure_spring_image(say)
    settings = Settings(
        model=args.model,
        image=image,
        tries=args.tries,
        max_steps=args.max_steps,
        time_limit=args.time_limit,
        context_budget=args.context_budget,
    )
    results = RESULTS_FOLDER / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    results.mkdir(parents=True)
    tries = run_benchmark(tasks, settings, results, docker_sandbox(image), say)
    text = summary(tries, settings)
    (results / "summary.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    say(f"\n{text}\n\nEverything is in {results}")
    return 0


def main(argv: list[str] | None = None) -> int:
    use_utf8()  # `run > log.txt` must not die on a character after an hour
    args = build_parser().parse_args(argv)
    try:
        return check(args.tasks) if args.command == "check" else run(args)
    except (TaskError, SandboxError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Finished tries are in the results folder.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
