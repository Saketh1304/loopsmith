"""Tests for the run's budget: the time limit, the retry allowance, and the
client wrapper that refuses requests once the time is up."""

import pytest

from loopsmith.budget import (
    DEFAULT_MAX_RETRIES,
    BudgetedClient,
    RunBudget,
    TimeLimitReached,
    describe_duration,
    describe_seconds,
)
from loopsmith.llm import Message, ModelError, ModelReply, Usage
from loopsmith.llm.fake import FakeClient


def test_without_a_time_limit_time_never_runs_out(clock):
    budget = RunBudget(clock=clock)
    clock.advance(1_000_000)

    assert budget.time_left() is None
    budget.check()  # does not raise


def test_time_left_counts_down_from_when_the_budget_was_made(clock):
    budget = RunBudget(time_limit_seconds=600, clock=clock)

    clock.advance(150)

    assert budget.time_left() == 450


def test_time_left_never_goes_below_zero(clock):
    budget = RunBudget(time_limit_seconds=60, clock=clock)

    clock.advance(500)

    assert budget.time_left() == 0


def test_check_raises_once_the_deadline_has_passed(clock):
    budget = RunBudget(time_limit_seconds=1_800, clock=clock)
    clock.advance(1_799)
    budget.check()  # one second left: fine

    clock.advance(1)

    with pytest.raises(TimeLimitReached, match="the run's time limit of 30 minutes ran out"):
        budget.check()


def test_running_out_of_time_is_a_model_error_that_is_never_retried():
    # Code that already handles model errors needs nothing new for it.
    error = TimeLimitReached("the run's time limit of 1 minute ran out")

    assert isinstance(error, ModelError)
    assert not error.retryable


@pytest.mark.parametrize(
    "seconds, text",
    [(1_800, "30 minutes"), (60, "1 minute"), (30, "30 seconds"), (90, "90 seconds")],
)
def test_a_limit_is_described_in_plain_words(seconds, text):
    assert describe_seconds(seconds) == text


def test_retries_are_taken_until_the_allowance_is_used_up():
    budget = RunBudget(max_retries=2)

    assert [budget.take_retry() for _ in range(3)] == [True, True, False]
    assert budget.retries_used == 2


def test_the_default_allowance_is_six_retries_a_run():
    assert RunBudget().max_retries == DEFAULT_MAX_RETRIES == 6


def test_no_cap_means_retries_never_run_out():
    budget = RunBudget(max_retries=None)

    assert all(budget.take_retry() for _ in range(100))


def test_the_client_passes_requests_on_while_there_is_time(clock):
    inner = FakeClient(["Hello."])
    client = BudgetedClient(inner, RunBudget(time_limit_seconds=60, clock=clock))

    reply = client.generate([Message("user", "hi")], system="Be brief.")

    assert reply.text == "Hello."
    assert inner.calls == [([Message("user", "hi")], "Be brief.", None)]


def test_the_client_refuses_a_request_once_time_is_up_without_sending_it(clock):
    # A refused request is never sent, so it costs no time and no quota.
    inner = FakeClient(["Hello."])
    client = BudgetedClient(inner, RunBudget(time_limit_seconds=60, clock=clock))
    clock.advance(60)

    with pytest.raises(TimeLimitReached):
        client.generate([Message("user", "hi")])

    assert inner.calls == []


def test_the_client_counts_what_the_answered_requests_used():
    budget = RunBudget()
    client = BudgetedClient(
        FakeClient(
            [
                ModelReply("a", usage=Usage(100, 10, 5), model="one"),
                ModelReply("b", usage=Usage(200, 20, 0), model="one"),
                ModelReply("c"),  # the provider gave no counts and no name
            ]
        ),
        budget,
    )

    for _ in range(3):
        client.generate([Message("user", "hi")])

    assert budget.model_calls == 3
    assert budget.usage == Usage(300, 30, 5)
    assert budget.models == {"one"}


# --- Time for waiting out overload (decision 91) ---


def test_overload_may_take_a_quarter_of_the_time_limit_at_most_ten_minutes(clock):
    assert RunBudget(time_limit_seconds=1800, clock=clock).overload_allowance == 450.0
    assert RunBudget(time_limit_seconds=7200, clock=clock).overload_allowance == 600.0
    assert RunBudget(clock=clock).overload_allowance is None  # no time limit
    assert RunBudget(clock=clock).overload_left() is None


def test_overload_waiting_is_counted_down(clock):
    budget = RunBudget(time_limit_seconds=1800, clock=clock)

    budget.spend_overload(45.0)
    budget.spend_overload(500.0)

    assert budget.overload_waited == 545.0
    assert budget.overload_left() == 0.0  # never below zero


def test_durations_are_written_in_minutes_and_seconds():
    assert describe_duration(450) == "7 min 30 s"
    assert describe_duration(600) == "10 min"
    assert describe_duration(50.4) == "50 s"
