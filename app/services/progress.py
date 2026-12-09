import time

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

KEY = "docq:progress:{}"
TTL_SECONDS = 24 * 3600

# Stage shares measured on a 554-page PDF; the success log has stage times to retune.
STAGES = {
    "reading": ("Reading pages", 0.50),
    "chunking": ("Splitting text", 0.01),
    "embedding": ("Embedding chunks", 0.48),
    "saving": ("Saving", 0.01),
}

# Below this an estimate swings too much to be worth showing.
MIN_FRACTION_FOR_ETA = 0.05


class ProgressReporter:
    """Worker side. Writes never raise: progress must not fail an ingestion."""

    def __init__(self, doc_id: str, client=None, clock=time.time):
        self.key = KEY.format(doc_id)
        self._client = client
        self._clock = clock
        self.started_at: float | None = None
        self._stage: str | None = None
        self._stage_started = 0.0
        self.timings: dict[str, float] = {}

    def _redis(self):
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(settings.myredis_url)
        return self._client

    def update(self, stage: str, done: int, total: int) -> None:
        now = self._clock()
        if self.started_at is None:
            self.started_at = now
        if stage != self._stage:
            self._close_stage(now)
            self._stage, self._stage_started = stage, now
        try:
            self._redis().hset(
                self.key,
                mapping={
                    "stage": stage,
                    "done": done,
                    "total": total,
                    "started_at": self.started_at,
                    "updated_at": now,
                },
            )
            self._redis().expire(self.key, TTL_SECONDS)
        except Exception:
            logger.warning("progress update failed", key=self.key, exc_info=True)

    def finish(self) -> dict[str, float]:
        self._close_stage(self._clock())
        try:
            self._redis().delete(self.key)
        except Exception:
            logger.warning("progress cleanup failed", key=self.key, exc_info=True)
        return self.timings

    def _close_stage(self, now: float) -> None:
        if self._stage is not None:
            self.timings[self._stage] = round(now - self._stage_started, 2)
            self._stage = None


def summarize(raw: dict, now: float) -> dict | None:
    data = {
        (k.decode() if isinstance(k, bytes) else k): (
            v.decode() if isinstance(v, bytes) else v
        )
        for k, v in (raw or {}).items()
    }
    stage = data.get("stage")
    if stage not in STAGES:
        return None
    done = int(float(data.get("done", 0)))
    total = max(int(float(data.get("total", 1))), 1)
    started_at = float(data.get("started_at", now))

    order = list(STAGES)
    before = sum(STAGES[s][1] for s in order[: order.index(stage)])
    fraction = min(before + STAGES[stage][1] * min(done / total, 1.0), 1.0)
    elapsed = max(now - started_at, 0.0)
    eta = (
        round(elapsed * (1 - fraction) / fraction)
        if fraction >= MIN_FRACTION_FOR_ETA
        else None
    )
    return {
        "stage": stage,
        "label": STAGES[stage][0],
        "done": done,
        "total": total,
        "percent": round(fraction * 100),
        "elapsed_seconds": round(elapsed),
        "eta_seconds": eta,
    }


_async_client = None


async def read_progress(doc_id: str, clock=time.time) -> dict | None:
    global _async_client
    try:
        if _async_client is None:
            from redis import asyncio as aioredis

            _async_client = aioredis.from_url(settings.myredis_url)
        raw = await _async_client.hgetall(KEY.format(doc_id))
    except Exception:
        logger.warning("progress read failed", document_id=doc_id, exc_info=True)
        return None
    return summarize(raw, clock())
