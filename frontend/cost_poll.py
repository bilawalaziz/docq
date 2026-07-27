"""State machine for waiting on Langfuse to cost a trace.

Split out of app.py because it is the one piece of UI logic with real
branching, and app.py cannot be imported without executing the whole Streamlit
page. Kept free of any streamlit import so it can be tested directly.
"""

WAITING = "waiting"
RESOLVED = "resolved"
NOT_PRICED = "not_priced"
TIMEOUT = "timeout"


def new_entry() -> dict:
    return {"status": WAITING, "attempts": 0}


def advance(entry: dict, payload: dict | None, max_attempts: int) -> dict:
    """Fold one poll response into the tracking entry.

    `payload` is None when the request itself failed, which is deliberately not
    treated as an answer: a Langfuse that is briefly unreachable should use up
    an attempt, not conclude that the trace has no cost.
    """
    if entry["status"] != WAITING:
        return entry

    updated = {**entry, "attempts": entry["attempts"] + 1}
    payload = payload or {}

    if payload.get("usd") is not None:
        return {
            **updated,
            "status": RESOLVED,
            "usd": payload["usd"],
            "observations": payload.get("observations", 0),
        }

    # A model Langfuse has no rate for will never acquire one by waiting, so
    # this is terminal rather than another lap of the poll.
    if payload.get("basis") == NOT_PRICED:
        return {**updated, "status": NOT_PRICED}

    if updated["attempts"] >= max_attempts:
        return {**updated, "status": TIMEOUT}
    return updated
