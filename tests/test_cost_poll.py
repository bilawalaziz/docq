"""Waiting on Langfuse to cost a trace.

The branching here decides whether the UI keeps asking, stops, or shows a
number, so it is worth testing even though the surrounding page is not.
"""

from frontend.cost_poll import (
    NOT_PRICED,
    RESOLVED,
    TIMEOUT,
    WAITING,
    advance,
    new_entry,
)


class TestAdvance:
    def test_a_cost_resolves(self):
        entry = advance(new_entry(), {"usd": 0.0012, "observations": 2}, 5)

        assert entry["status"] == RESOLVED
        assert entry["usd"] == 0.0012
        assert entry["observations"] == 2

    def test_an_empty_response_keeps_waiting(self):
        entry = advance(new_entry(), {"usd": None, "basis": "unavailable"}, 5)

        assert entry["status"] == WAITING
        assert entry["attempts"] == 1

    def test_an_unpriced_model_stops_immediately(self):
        # Waiting longer will never produce a rate, so this is terminal.
        entry = advance(new_entry(), {"usd": None, "basis": NOT_PRICED}, 5)

        assert entry["status"] == NOT_PRICED

    def test_gives_up_after_the_attempt_budget(self):
        entry = new_entry()
        for _ in range(3):
            entry = advance(entry, {}, 3)

        assert entry["status"] == TIMEOUT
        assert entry["attempts"] == 3

    def test_a_failed_request_spends_an_attempt_but_is_not_a_verdict(self):
        # None means the request itself failed. A Langfuse that is briefly
        # unreachable must not read as "this trace has no cost".
        entry = advance(new_entry(), None, 5)

        assert entry["status"] == WAITING
        assert entry["attempts"] == 1

    def test_a_resolved_entry_is_never_polled_again(self):
        resolved = advance(new_entry(), {"usd": 0.5}, 5)

        assert advance(resolved, {"usd": 9.9}, 5) == resolved

    def test_a_terminal_entry_does_not_burn_attempts(self):
        timed_out = {"status": TIMEOUT, "attempts": 3}

        assert advance(timed_out, {}, 5)["attempts"] == 3

    def test_does_not_mutate_the_entry_it_is_given(self):
        entry = new_entry()
        advance(entry, {"usd": 1.0}, 5)

        assert entry == {"status": WAITING, "attempts": 0}
