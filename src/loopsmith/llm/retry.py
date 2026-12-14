"""Retries for temporary model failures.

`RetryingClient` wraps any ModelClient and is itself a ModelClient, so
the agent cannot tell the difference. This is the decorator pattern.
"""

import random
import time
from typing import Callable

from loopsmith.budget import RunBudget, describe_duration
from loopsmith.llm.base import (
    LONG_WAIT_SECONDS,
    Message,
    ModelClient,
    ModelError,
    ModelReply,
    ToolSpec,
)

MAX_ATTEMPTS = 4
BASE_DELAY_SECONDS = 2.0
MAX_DELAY_SECONDS = 60.0

# "This model is currently experiencing high demand." An overload like that
# lasts minutes, not seconds: in live runs, retries 2 to 11 seconds apart all
# failed on bad days. So a 503 starts from a longer wait, about 15, 30 and
# then 60 seconds (decision 76). A timeout counts as overload too: on
# 2026-12-13 they came mixed in with the 503s (decision 91).
OVERLOADED_STATUS = 503
OVERLOADED_BASE_DELAY_SECONDS = 15.0

# In a run with a time limit, overload is waited out for up to the run's
# overload allowance (budget.py), in gaps that keep doubling up to this:
# about 15, 30, 60, 120, then 240 seconds. Long gaps mean few attempts,
# and failed attempts seem to count against the free tier's daily quota.
PATIENT_MAX_DELAY_SECONDS = 240.0

# "Slow down": the server says how long to wait, and the retry usually
# works. These do not use the run's retry allowance.
RATE_LIMITED_STATUS = 429

# Called before each wait with (error, seconds to wait, attempt number).
RetryObserver = Callable[[ModelError, float, int], None]


class RetryingClient:
    def __init__(
        self,
        inner: ModelClient,
        max_attempts: int = MAX_ATTEMPTS,
        sleep: Callable[[float], None] = time.sleep,
        on_retry: RetryObserver | None = None,
        budget: RunBudget | None = None,
    ):
        self._inner = inner
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._on_retry = on_retry
        # The run's deadline and retry allowance (decisions 74 and 76).
        # None keeps the old behaviour: no deadline, no cap across calls.
        self._budget = budget

    def generate(
        self,
        messages: list[Message],
        system: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> ModelReply:
        attempt = 1
        while True:
            try:
                return self._inner.generate(messages, system=system, tools=tools)
            except ModelError as error:
                # A bad key or an unknown model fails the same way every
                # time, so only errors marked retryable are tried again.
                if not error.retryable:
                    raise
                # In a run with a time limit, overload is waited out by time,
                # not by a count of attempts (decision 91).
                patient = self._patient_with(error)
                if not patient and attempt >= self._max_attempts:
                    raise
                # "Retry in 18 hours" means a daily quota is used up. The
                # waits here are capped at a minute, so every retry would
                # fail the same way. Stop now and report it.
                if error.retry_after is not None and error.retry_after > LONG_WAIT_SECONDS:
                    raise
                base = OVERLOADED_BASE_DELAY_SECONDS if is_overload(error) else BASE_DELAY_SECONDS
                cap = PATIENT_MAX_DELAY_SECONDS if patient else MAX_DELAY_SECONDS
                delay = backoff_delay(attempt, error.retry_after, base=base, cap=cap)
                if patient:
                    delay = self._fit_overload_wait(delay)
                if self._budget is not None:
                    self._spend_budget(error, delay, patient)
                if self._on_retry is not None:
                    self._on_retry(error, delay, attempt)
                self._sleep(delay)
                attempt += 1

    def _patient_with(self, error: ModelError) -> bool:
        """Whether this failure is waited out by time: overload, in a run
        with a time limit."""
        return (
            self._budget is not None
            and self._budget.overload_allowance is not None
            and is_overload(error)
        )

    def _fit_overload_wait(self, delay: float) -> float:
        """The wait, shortened to the overload time the run has left. When
        not even the shortest overload wait is left, it stays as it is:
        _spend_budget then stops the retry, after the deadline check."""
        left = self._budget.overload_left()
        return min(delay, left) if left >= OVERLOADED_BASE_DELAY_SECONDS else delay

    def _spend_budget(self, error: ModelError, delay: float, patient: bool) -> None:
        """Check the run's budget before waiting to retry. Raises when the
        retry must not happen."""
        budget = self._budget
        time_left = budget.time_left()
        if time_left is not None and delay >= time_left:
            # Waiting would pass the deadline, and the request after it would
            # be refused anyway. Stop now instead of sleeping for nothing.
            reason = f"HTTP {error.status}" if error.status is not None else str(error)
            raise budget.out_of_time(
                f"would run out before the next retry (after: {reason})"
            ) from error
        if patient:
            if budget.overload_left() < OVERLOADED_BASE_DELAY_SECONDS:
                allowance = describe_duration(budget.overload_allowance)
                raise ModelError(
                    f"{end_sentence(str(error))} Not retried: the model stayed "
                    f"overloaded for the {allowance} this run may spend waiting "
                    "for it. Try again later.",
                    status=error.status,
                    retryable=False,
                    timed_out=error.timed_out,
                ) from error
            budget.spend_overload(delay)  # overload is counted in time
            return
        if error.status != RATE_LIMITED_STATUS and not budget.take_retry():
            # Failed attempts seem to count against the free tier's daily
            # quota, so on a bad day the run stops early (decision 76).
            raise ModelError(
                f"{end_sentence(str(error))} Not retried: this run has already "
                f"used all {budget.max_retries} of its retries, so the model "
                "server seems to be struggling. Try again later.",
                status=error.status,
                retryable=False,
            ) from error


def is_overload(error: ModelError) -> bool:
    """A 503 "high demand", or no answer in time: the model is overloaded."""
    return error.status == OVERLOADED_STATUS or error.timed_out


def end_sentence(text: str) -> str:
    """The text with a full stop added if it does not end a sentence yet,
    so that "Not retried: ..." can follow it (decision 92).

    "...timed out" gets one. Text that already ends in ".", "!" or "?" does
    not, nor does Gemini's "... (HTTP 503: ...)": its parentheses follow a
    full sentence, and a stop after them would read ".)."
    """
    text = text.rstrip()
    return text if text.endswith((".", "!", "?", ")")) else text + "."


def backoff_delay(
    attempt: int,
    retry_after: float | None = None,
    base: float = BASE_DELAY_SECONDS,
    cap: float = MAX_DELAY_SECONDS,
) -> float:
    """How long to wait before the next attempt.

    Double the wait each time (2s, 4s, 8s... from a `base` of 2 seconds)
    and add a random part, so that many clients that failed together do
    not all retry at the same instant. Our own wait is capped at `cap`: a
    minute, or longer when overload is waited out (decision 91).

    If the server said how long to wait, wait at least that long, even
    past the cap (decision 58): a retry before the server's time can only
    fail again. Waits too long to sit through never get here; the client
    stops at LONG_WAIT_SECONDS instead. The server's figure is a minimum,
    never a shortcut: Gemini sometimes suggests under a second, and
    retrying that quickly just fails again.
    """
    delay = base * (2 ** (min(attempt, 30) - 1))  # 30: no float overflow, ever
    delay += random.uniform(0, delay / 2)
    delay = min(delay, cap)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return delay
