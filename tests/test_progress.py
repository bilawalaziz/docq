from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.services.progress import STAGES, ProgressReporter, summarize
from frontend.upload_progress import describe


class FakeRedis:
    def __init__(self):
        self.data = {}

    def hset(self, key, mapping):
        self.data.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})

    def expire(self, key, seconds):
        pass

    def delete(self, key):
        self.data.pop(key, None)


class BrokenRedis:
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise ConnectionError("redis down")

        return fail


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_stage_weights_cover_the_whole_run():
    assert sum(weight for _, weight in STAGES.values()) == pytest.approx(1.0)


def test_summary_counts_finished_stages_and_the_current_one():
    raw = {"stage": "embedding", "done": "50", "total": "100", "started_at": "1000"}
    summary = summarize(raw, now=1094)
    # reading + chunking finished (0.51), half of embedding (0.24)
    assert summary["percent"] == 75
    assert summary["label"] == "Embedding chunks"
    assert (summary["done"], summary["total"]) == (50, 100)
    assert summary["elapsed_seconds"] == 94
    assert summary["eta_seconds"] == round(94 * (1 - 0.75) / 0.75)


def test_summary_reads_bytes_as_redis_returns_them():
    raw = {b"stage": b"reading", b"done": b"9", b"total": b"10", b"started_at": b"1000"}
    assert summarize(raw, now=1010)["percent"] == round(0.50 * 0.9 * 100)


def test_no_estimate_until_enough_is_done():
    raw = {"stage": "reading", "done": "1", "total": "100", "started_at": "1000"}
    assert summarize(raw, now=1001)["eta_seconds"] is None


def test_zero_total_does_not_divide_by_zero():
    raw = {"stage": "embedding", "done": "0", "total": "0", "started_at": "1000"}
    assert summarize(raw, now=1001)["percent"] == 51


@pytest.mark.parametrize("raw", [{}, None, {"stage": "unknown"}])
def test_missing_or_unknown_progress_is_none(raw):
    assert summarize(raw, now=1000) is None


def test_reporter_writes_progress_and_clears_it_when_done():
    redis, clock = FakeRedis(), Clock()
    reporter = ProgressReporter("doc-1", client=redis, clock=clock)

    reporter.update("reading", 0, 10)
    clock.now += 4
    reporter.update("reading", 10, 10)
    reporter.update("embedding", 0, 3)
    clock.now += 2
    stored = redis.data["docq:progress:doc-1"]
    assert stored["stage"] == "embedding"
    assert stored["started_at"] == "1000.0"

    timings = reporter.finish()
    assert timings == {"reading": 4.0, "embedding": 2.0}
    assert "docq:progress:doc-1" not in redis.data


def test_reporter_never_raises_when_redis_is_down():
    reporter = ProgressReporter("doc-1", client=BrokenRedis(), clock=Clock())
    reporter.update("reading", 1, 2)
    assert reporter.finish() == {"reading": 0.0}


def test_label_shows_counts_percent_and_time_left():
    status = {
        "status": "processing",
        "progress": {
            "label": "Embedding chunks",
            "done": 320,
            "total": 984,
            "percent": 62,
            "eta_seconds": 75,
        },
    }
    assert describe(status, 10) == (
        62,
        "Embedding chunks 320/984 · 62% · about 1m 15s left",
    )


def test_label_without_estimate():
    status = {
        "status": "processing",
        "progress": {"label": "Reading pages", "done": 1, "total": 300, "percent": 0,
                     "eta_seconds": None},
    }
    assert describe(status, 1) == (0, "Reading pages 1/300 · 0%")


def test_queued_then_warns_that_the_worker_may_be_down():
    assert describe({"status": "uploaded", "progress": None}, 5) == (
        0,
        "Queued, waiting for a worker…",
    )
    percent, text = describe({"status": "uploaded", "progress": None}, 95)
    assert percent == 0
    assert text == "Still queued after 1m 35s. Check that the worker is running."


def test_processing_before_first_update():
    assert describe({"status": "processing", "progress": None}, 1) == (0, "Starting…")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "state, expect_progress", [("processing", True), ("uploaded", True), ("ready", False)]
)
async def test_status_endpoint_includes_progress_only_in_flight(
    monkeypatch, state, expect_progress
):
    import app.api.documents as documents
    from app.main import create_app

    doc = SimpleNamespace(id="doc-1", status=state, error_message=None)
    reported = {"stage": "reading", "percent": 10}
    reads = []

    async def fake_status(document_id):
        return doc

    async def fake_read(document_id):
        reads.append(document_id)
        return reported

    monkeypatch.setattr(documents, "get_doc_status", fake_status)
    monkeypatch.setattr(documents, "read_progress", fake_read)

    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/documents/doc-1/status")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == state
    assert body["progress"] == (reported if expect_progress else None)
    assert reads == (["doc-1"] if expect_progress else [])
