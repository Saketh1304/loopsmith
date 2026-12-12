"""Retries for temporary model failures.

`RetryingClient` wraps any ModelClient and is itself a ModelClient, so
the agent cannot tell the difference. This is the decorator pattern.
"""

import random
import time
from typing import Callable

from loopsmith.budget import RunBudget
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
# then 60 seconds (decision 76).
OVERLOADED_STATUS = 503
OVERLOADED_BASE_DELAY_SECONDS = 15.0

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
                if not error.retryable or attempt >= self._max_attempts:
                    raise
                # "Retry in 18 hours" means a daily quota is used up. The
                # waits here are capped at a minute, so every retry would
                # fail the same way. Stop now and report it.
                if error.retry_after is not None and error.retry_after > LONG_WAIT_SECONDS:
                    raise
                base = (
                    OVERLOADED_BASE_DELAY_SECONDS
                    if error.status == OVERLOADED_STATUS
                    else BASE_DELAY_SECONDS
                )
                delay = backoff_delay(attempt, error.retry_after, base=base)
                if self._budget is not None:
                    self._spend_budget(error, delay)
                if self._on_retry is not None:
                    self._on_retry(error, delay, attempt)
                self._sleep(delay)
                attempt += 1

    def _spend_budget(self, error: ModelError, delay: float) -> None:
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
        if error.status != RATE_LIMITED_STATUS and not budget.take_retry():
            # Failed attempts seem to count against the free tier's daily
            # quota, so on a bad day the run stops early (decision 76).
            raise ModelError(
                f"{error} Not retried: this run has already used all "
                f"{budget.max_retries} of its retries, so the model server seems "
                "to be struggling. Try again later.",
                status=error.status,
                retryable=False,
            ) from error


def backoff_delay(
    attempt: int, retry_after: float | None = None, base: float = BASE_DELAY_SECONDS
) -> float:
    """How long to wait before the next attempt.

    Double the wait each time (2s, 4s, 8s... from a `base` of 2 seconds)
    and add a random part, so that many clients that failed together do
    not all retry at the same instant. Our own wait is capped at a minute.

    If the server said how long to wait, wait at least that long, even
    past the cap (decision 58): a retry before the server's time can only
    fail again. Waits too long to sit through never get here; the client
    stops at LONG_WAIT_SECONDS instead. The server's figure is a minimum,
    never a shortcut: Gemini sometimes suggests under a second, and
    retrying that quickly just fails again.
    """
    delay = base * (2 ** (attempt - 1))
    delay += random.uniform(0, delay / 2)
    delay = min(delay, MAX_DELAY_SECONDS)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return delay
