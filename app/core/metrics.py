from prometheus_client import Counter, Gauge, Histogram

# Low-cardinality labels only.

CACHE_HITS = Counter("semantic_cache_hits_total", "Lookups answered from the cache.")
CACHE_MISSES = Counter(
    "semantic_cache_misses_total", "Lookups that found no entry above the threshold."
)
CACHE_BYPASSES = Counter(
    "semantic_cache_bypass_total",
    "Requests that skipped the cache because it could not be used safely.",
    ["reason"],
)
CACHE_ERRORS = Counter(
    "semantic_cache_errors_total", "Cache operations that failed.", ["operation"]
)
CACHE_LOOKUP_SECONDS = Histogram(
    "semantic_cache_lookup_duration_seconds", "Vector search plus payload read."
)
CACHE_EMBEDDING_SECONDS = Histogram(
    "semantic_cache_embedding_duration_seconds", "Embedding the question."
)
CACHE_WRITE_SECONDS = Histogram(
    "semantic_cache_write_duration_seconds", "Storing a generated answer."
)
CACHE_HIT_RATIO = Gauge(
    "semantic_cache_hit_ratio",
    "Hits over hits plus misses since this process started.",
)

_hits = 0
_misses = 0


def record_lookup(hit: bool) -> None:
    global _hits, _misses
    if hit:
        _hits += 1
        CACHE_HITS.inc()
    else:
        _misses += 1
        CACHE_MISSES.inc()
    CACHE_HIT_RATIO.set(_hits / (_hits + _misses))
