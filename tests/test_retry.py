import random

import pytest

from loopsmith.budget import RunBudget, TimeLimitReached
from loopsmith.llm import Message, ModelError, ModelReply
from loopsmith.llm.retry import (
    MAX_DELAY_SECONDS,
    PATIENT_MAX_DELAY_SECONDS,
    OVERLOADED_BASE_DELAY_SECONDS,
    RetryingClient,
    backoff_delay,
    end_sentence,
)


class FlakyClient:
    """Raises the given errors in order, then answers. A None in the list
    answers that one attempt, so one client can serve several calls."""

    def __init__(self, errors: list[ModelError | None]):
        self._errors = list(errors)
        self.attempts = 0

    def generate(self, messages, system=None, tools=None):
        self.attempts += 1
        if self._errors:
            error = self._errors.pop(0)
            if error is not None:
                raise error
        return ModelReply(text="ok")


def rate_limited(retry_after=None) -> ModelError:
    return ModelError("Rate limit", status=429, retryable=True, retry_after=retry_after)


def test_retries_until_the_call_succeeds():
    inner = FlakyClient([rate_limited(), rate_limited()])
    waits = []

    reply = RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert reply.text == "ok"
    assert inner.attempts == 3
    assert len(waits) == 2
    assert waits[1] > waits[0]  # each wait is longer than the last


def test_non_retryable_error_is_raised_at_once():
    inner = FlakyClient([ModelError("Bad key", status=403, retryable=False)])
    waits = []

    with pytest.raises(ModelError, match="Bad key"):
        RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert inner.attempts == 1
    assert waits == []


def test_gives_up_after_max_attempts():
    inner = FlakyClient([rate_limited() for _ in range(10)])
    waits = []

    with pytest.raises(ModelError, match="Rate limit"):
        RetryingClient(inner, max_attempts=3, sleep=waits.append).generate(
            [Message("user", "hi")]
        )

    assert inner.attempts == 3
    assert len(waits) == 2


def test_uses_the_wait_the_server_asked_for():
    inner = FlakyClient([rate_limited(retry_after=7.0)])
    waits = []

    RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert waits == [7.0]


def test_observer_is_told_about_each_retry():
    inner = FlakyClient([rate_limited(retry_after=30.0)])
    seen = []

    RetryingClient(
        inner,
        sleep=lambda seconds: None,
        on_retry=lambda error, delay, attempt: seen.append((error.status, delay, attempt)),
    ).generate([Message("user", "hi")])

    assert seen == [(429, 30.0, 1)]


def test_backoff_doubles_and_is_capped():
    assert 2.0 <= backoff_delay(1) <= 3.0
    assert 4.0 <= backoff_delay(2) <= 6.0
    assert 8.0 <= backoff_delay(3) <= 12.0
    assert backoff_delay(20) == MAX_DELAY_SECONDS


def test_the_servers_wait_wins_even_past_our_own_cap():
    # Retrying after 60 seconds when the server said 120 can only fail
    # again and waste an attempt.
    assert backoff_delay(1, retry_after=120.0) == 120.0
    assert backoff_delay(20, retry_after=200.0) == 200.0


def test_a_tiny_server_delay_does_not_shorten_the_backoff():
    # Seen in a real run: Gemini answered 429 with a suggested wait of
    # under a second, the retry went out at once and failed again.
    assert 2.0 <= backoff_delay(1, retry_after=0.0) <= 3.0
    assert 4.0 <= backoff_delay(2, retry_after=0.4) <= 6.0


def test_a_longer_server_delay_wins_over_the_backoff():
    assert backoff_delay(1, retry_after=34.0) == 34.0


def test_a_very_long_server_wait_is_not_retried():
    # "Retry in 18 hours" is a used-up daily quota. Waiting a minute and
    # trying again cannot work, so the error is raised at once.
    inner = FlakyClient([rate_limited(retry_after=64_903.0)])
    waits = []

    with pytest.raises(ModelError):
        RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert inner.attempts == 1
    assert waits == []


def test_a_wait_of_a_few_minutes_is_retried_after_the_full_wait():
    inner = FlakyClient([rate_limited(retry_after=120.0)])
    waits = []

    RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert waits == [120.0]
    assert inner.attempts == 2


# --- Overload and the run's budget (decisions 74 and 76) ---


def overloaded() -> ModelError:
    return ModelError("High demand", status=503, retryable=True)


def server_error() -> ModelError:
    return ModelError("Internal error", status=500, retryable=True)


def timed_out() -> ModelError:
    return ModelError("Could not reach the model server: timed out", retryable=True, timed_out=True)


def test_an_overloaded_server_gets_longer_waits():
    # Retries 2 to 11 seconds apart all failed on overloaded days.
    inner = FlakyClient([overloaded(), overloaded(), overloaded()])
    waits = []

    RetryingClient(inner, sleep=waits.append).generate([Message("user", "hi")])

    assert 15.0 <= waits[0] <= 22.5
    assert 30.0 <= waits[1] <= 45.0
    assert waits[2] == MAX_DELAY_SECONDS


def test_the_longer_waits_are_only_for_overload():
    waits = []
    RetryingClient(FlakyClient([server_error()]), sleep=waits.append).generate(
        [Message("user", "hi")]
    )
    assert 2.0 <= waits[0] <= 3.0


def test_a_timeout_counts_as_overload():
    # Decision 91 replaces decision 76's "a timeout already took a minute":
    # on 2026-12-13 the timeouts came mixed in with 503s, and a retry two
    # seconds later only timed out again.
    waits = []
    RetryingClient(FlakyClient([timed_out()]), sleep=waits.append).generate(
        [Message("user", "hi")]
    )
    assert 15.0 <= waits[0] <= 22.5


def test_backoff_from_the_overload_base_doubles_and_is_capped():
    base = OVERLOADED_BASE_DELAY_SECONDS
    assert 15.0 <= backoff_delay(1, base=base) <= 22.5
    assert 30.0 <= backoff_delay(2, base=base) <= 45.0
    assert backoff_delay(3, base=base) == MAX_DELAY_SECONDS


def test_a_wait_that_fits_before_the_deadline_is_made(clock):
    inner = FlakyClient([rate_limited(retry_after=7.0)])
    waits = []
    budget = RunBudget(time_limit_seconds=60, clock=clock)

    RetryingClient(inner, sleep=waits.append, budget=budget).generate([Message("user", "hi")])

    assert waits == [7.0]


def test_a_wait_past_the_deadline_is_not_made(clock):
    # Ten seconds are left and an overload wait is at least fifteen: the
    # request after the wait would be refused anyway, so stop now.
    inner = FlakyClient([overloaded()])
    waits = []
    budget = RunBudget(time_limit_seconds=10, clock=clock)

    with pytest.raises(TimeLimitReached, match=r"would run out before the next retry \(after: HTTP 503\)"):
        RetryingClient(inner, sleep=waits.append, budget=budget).generate([Message("user", "hi")])

    assert waits == []
    assert inner.attempts == 1


def test_retries_stop_once_the_run_has_used_its_allowance():
    # The allowance is shared by every call in the run: the first call
    # uses both retries, so the second call's failure is not retried.
    inner = FlakyClient([server_error(), server_error(), None, server_error()])
    waits = []
    client = RetryingClient(inner, sleep=waits.append, budget=RunBudget(max_retries=2))

    assert client.generate([Message("user", "first")]).text == "ok"
    with pytest.raises(ModelError, match="already used all 2 of its retries") as error_info:
        client.generate([Message("user", "second")])

    assert str(error_info.value).startswith("Internal error. Not retried: ")
    assert not error_info.value.retryable
    assert len(waits) == 2
    assert inner.attempts == 4


def test_slow_down_answers_do_not_use_the_allowance():
    # A 429 comes with the server's own wait and usually works next time.
    inner = FlakyClient([rate_limited(retry_after=1.0), rate_limited(retry_after=1.0)])
    budget = RunBudget(max_retries=0)

    reply = RetryingClient(inner, sleep=lambda seconds: None, budget=budget).generate(
        [Message("user", "hi")]
    )

    assert reply.text == "ok"
    assert budget.retries_used == 0


# --- Waiting out overload in a run with a time limit (decision 91) ---


@pytest.fixture
def steady(monkeypatch):
    """No random part in the waits, so they can be checked exactly."""
    monkeypatch.setattr(random, "uniform", lambda low, high: 0.0)


def test_a_timed_run_waits_out_overload_in_growing_gaps(clock, steady):
    # 30 minutes allow 7.5 minutes of waiting: gaps double up to 240 s,
    # and the last one is cut to what is left.
    inner = FlakyClient([overloaded() for _ in range(5)])
    waits = []
    budget = RunBudget(time_limit_seconds=1800, clock=clock)

    reply = RetryingClient(inner, sleep=waits.append, budget=budget).generate(
        [Message("user", "hi")]
    )

    assert reply.text == "ok"
    assert waits == [15.0, 30.0, 60.0, 120.0, 225.0]
    assert inner.attempts == 6  # past the four attempts of an untimed run
    assert budget.overload_left() == 0.0
    assert budget.retries_used == 0  # overload is counted in time, not retries


def test_gaps_stop_doubling_at_the_cap_and_the_allowance_is_at_most_ten_minutes(
    clock, steady
):
    base = OVERLOADED_BASE_DELAY_SECONDS
    assert backoff_delay(6, base=base, cap=PATIENT_MAX_DELAY_SECONDS) == 240.0  # not 480
    inner = FlakyClient([overloaded() for _ in range(6)])
    waits = []
    budget = RunBudget(time_limit_seconds=7200, clock=clock)  # 2 hours: still 10 minutes

    RetryingClient(inner, sleep=waits.append, budget=budget).generate([Message("user", "hi")])

    assert budget.overload_allowance == 600.0
    assert waits == [15.0, 30.0, 60.0, 120.0, 240.0, 135.0]  # the last cut to what is left


def test_overload_stops_once_its_time_is_spent(clock, steady):
    inner = FlakyClient([overloaded() for _ in range(10)])
    waits = []
    budget = RunBudget(time_limit_seconds=240, clock=clock)  # a minute of overload

    with pytest.raises(ModelError) as error_info:
        RetryingClient(inner, sleep=waits.append, budget=budget).generate(
            [Message("user", "hi")]
        )

    assert waits == [15.0, 30.0, 15.0]
    message = str(error_info.value)
    assert "the model stayed overloaded for the 1 min this run may spend waiting" in message
    assert "Try again later." in message
    assert not error_info.value.retryable


def test_an_untimed_run_keeps_four_attempts_for_overload(steady):
    inner = FlakyClient([overloaded() for _ in range(10)])
    waits = []
    budget = RunBudget()

    with pytest.raises(ModelError, match="High demand"):
        RetryingClient(inner, sleep=waits.append, budget=budget).generate(
            [Message("user", "hi")]
        )

    assert waits == [15.0, 30.0, 60.0]
    assert budget.retries_used == 3


def test_overload_leaves_the_retry_allowance_for_other_errors(clock, steady):
    # Two overload waits, then a server error that still has its retry.
    inner = FlakyClient([overloaded(), overloaded(), None, server_error()])
    budget = RunBudget(time_limit_seconds=1800, max_retries=1, clock=clock)
    client = RetryingClient(inner, sleep=lambda seconds: None, budget=budget)

    assert client.generate([Message("user", "first")]).text == "ok"
    assert client.generate([Message("user", "second")]).text == "ok"
    assert budget.retries_used == 1
    assert budget.overload_waited == 45.0


def test_a_timeout_is_waited_out_like_a_503(clock, steady):
    inner = FlakyClient([timed_out(), overloaded(), timed_out()])
    waits = []
    budget = RunBudget(time_limit_seconds=1800, clock=clock)

    RetryingClient(inner, sleep=waits.append, budget=budget).generate([Message("user", "hi")])

    assert waits == [15.0, 30.0, 60.0]
    assert budget.retries_used == 0


# --- How a "Not retried" message reads (decision 92) ---


def test_a_spent_overload_after_a_timeout_reads_as_two_sentences(clock, steady):
    # Seen live on 2026-12-15 (run 49366379870): "... The read operation
    # timed out Not retried: the model stayed overloaded ...", with no full
    # stop between the error and what loopsmith adds.
    inner = FlakyClient([timed_out() for _ in range(10)])
    budget = RunBudget(time_limit_seconds=240, clock=clock)  # a minute of overload

    with pytest.raises(ModelError) as error_info:
        RetryingClient(inner, sleep=lambda seconds: None, budget=budget).generate(
            [Message("user", "hi")]
        )

    assert str(error_info.value).startswith(
        "Could not reach the model server: timed out. Not retried: the model stayed overloaded"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Could not reach the model server: timed out", "Could not reach the model server: timed out."),
        ("High demand", "High demand."),
        ("timed out \n", "timed out."),
        ("The model returned an empty answer (finish reason: STOP).", "unchanged"),
        ("Is the key right?", "unchanged"),
        ("Stop!", "unchanged"),
        # Gemini's errors: a full sentence, then the details in parentheses.
        ("The model server had a problem. Try again shortly. (HTTP 503: Busy.)", "unchanged"),
        ("The request failed. (HTTP 418: no details given)", "unchanged"),
    ],
)
def test_end_sentence_adds_a_full_stop_only_where_one_is_missing(text, expected):
    assert end_sentence(text) == (text if expected == "unchanged" else expected)
