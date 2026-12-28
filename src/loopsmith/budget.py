"""The run's budget: how long a run may take and how many retries it may use.

A run nobody watches (phase 4) needs a firm end: a cloud job has a fixed
slot, and the free tier allows only a few requests a day. One RunBudget is
made when the run starts and handed to everything that waits, so all of it
works to the same deadline (decision 74):

- BudgetedClient refuses a new model request once the time is up;
- RetryingClient never waits past the deadline, and stops retrying once
  the run has used its retries (decision 76);
- run_command gives a command only the time that is left.

Passing one deadline down to every part of the work is called deadline
propagation. gRPC sends a deadline along with every call in the same way;
in Java its Deadline class does the job of RunBudget's time limit.
"""

import time
from typing import Callable

from loopsmith.llm.base import Message, ModelClient, ModelError, ModelReply, ToolSpec, Usage

# How many failed model calls a whole run may try again, the main agent,
# sub-agents and summaries together (decision 76). Each call still gets up
# to four attempts; this caps the total, so a run on a bad day stops early
# and leaves the rest of the day's quota for later.
DEFAULT_MAX_RETRIES = 6

# With a time limit, waiting out an overloaded model (503s and timeouts)
# may take up to this share of it, but never more than OVERLOAD_MAX_SECONDS
# (decision 91). Those waits do not use the retry allowance above: overload
# is budgeted in time, everything else by count.
OVERLOAD_SHARE = 0.25
OVERLOAD_MAX_SECONDS = 600.0

# Returns seconds that only ever go forward. A monotonic clock, unlike the
# time of day, never jumps when the computer's clock is set: the same
# difference as System.nanoTime() and System.currentTimeMillis() in Java.
Clock = Callable[[], float]


class TimeLimitReached(ModelError):
    """The run's time limit ran out before a model request could be sent.

    It is a ModelError that is never retried, so code that already handles
    model errors needs nothing new. The agent loop ends the run with it as
    it does at the step limit (decision 75).
    """

    def __init__(self, message: str):
        super().__init__(message, retryable=False)


def describe_seconds(seconds: float) -> str:
    """'30 minutes', '1 minute' or '45 seconds'."""
    if seconds >= 60 and seconds % 60 == 0:
        minutes = int(seconds // 60)
        return f"{minutes} minute" + ("" if minutes == 1 else "s")
    return f"{seconds:g} seconds"


def describe_duration(seconds: float) -> str:
    """A rounded duration such as '7 min 30 s', '50 s' or '10 min'."""
    whole = round(seconds)
    minutes, rest = divmod(whole, 60)
    if minutes and rest:
        return f"{minutes} min {rest} s"
    return f"{minutes} min" if minutes else f"{rest} s"


class RunBudget:
    """The time limit and the retry allowance of one run.

    `time_limit_seconds` None means no time limit, which is the default for
    a run someone watches; `max_retries` None means no cap on retries. The
    clock starts when the budget is made.
    """

    def __init__(
        self,
        time_limit_seconds: float | None = None,
        max_retries: int | None = DEFAULT_MAX_RETRIES,
        clock: Clock = time.monotonic,
    ):
        self._clock = clock
        self.time_limit_seconds = time_limit_seconds
        self._deadline = None if time_limit_seconds is None else clock() + time_limit_seconds
        self.max_retries = max_retries
        self.retries_used = 0
        # How long overload may be waited out in this run; None without a
        # time limit, where today's few attempts per call stay (decision 91).
        self.overload_allowance = (
            None
            if time_limit_seconds is None
            else min(OVERLOAD_MAX_SECONDS, time_limit_seconds * OVERLOAD_SHARE)
        )
        self.overload_waited = 0.0
        # What the run has spent on the model so far, for --report (decision
        # 93): answered calls, their tokens, and which models answered.
        self.model_calls = 0
        self.usage = Usage()
        self.models: set[str] = set()

    def count_reply(self, reply: ModelReply) -> None:
        self.model_calls += 1
        if reply.usage is not None:
            self.usage = self.usage + reply.usage
        if reply.model is not None:
            self.models.add(reply.model)

    def overload_left(self) -> float | None:
        """Seconds of overload waiting the run has left; None without a
        time limit."""
        if self.overload_allowance is None:
            return None
        return max(0.0, self.overload_allowance - self.overload_waited)

    def spend_overload(self, seconds: float) -> None:
        self.overload_waited += seconds

    def time_left(self) -> float | None:
        """Seconds until the deadline, never below 0; None without a limit."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - self._clock())

    def time_limit_text(self) -> str:
        return describe_seconds(self.time_limit_seconds or 0)

    def out_of_time(self, detail: str = "ran out") -> TimeLimitReached:
        """The error to raise, worded the same wherever time runs out."""
        return TimeLimitReached(f"the run's time limit of {self.time_limit_text()} {detail}")

    def check(self) -> None:
        """Raise TimeLimitReached if the deadline has passed."""
        left = self.time_left()
        if left is not None and left <= 0:
            raise self.out_of_time()

    def take_retry(self) -> bool:
        """Use one retry of the run's allowance. False when none are left."""
        if self.max_retries is not None and self.retries_used >= self.max_retries:
            return False
        self.retries_used += 1
        return True


class BudgetedClient:
    """Refuses to send a model request once the run's time is up, and counts
    what the answered ones used.

    It wraps the client the way RetryingClient does (decision 27): the main
    agent, its sub-agents and the summary calls all share one client, so
    this one check covers every request. A refused request is never sent,
    so it costs no time and no quota.
    """

    def __init__(self, inner: ModelClient, budget: RunBudget):
        self._inner = inner
        self._budget = budget

    def generate(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> ModelReply:
        self._budget.check()
        reply = self._inner.generate(messages, system=system, tools=tools)
        self._budget.count_reply(reply)
        return reply
