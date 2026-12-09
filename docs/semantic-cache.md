# Semantic cache

A question that means the same as one already answered gets the stored answer
back without retrieval or generation. Off by default (`SEMANTIC_CACHE_ENABLED`).

## Which cache this is

| Kind | Key | Reuses | Here |
|---|---|---|---|
| Exact query cache | the question text | the answer | no: paraphrases never match |
| **Semantic cache** | **the question's embedding, by cosine** | **the answer and its sources** | **yes** |
| Retrieval cache | the question | the retrieved chunks; still generates | no |
| LLM response cache | the full prompt | the completion | no: prompts include retrieved text, so they rarely repeat exactly |

## Request lifecycle

```text
question
  -> input guard (redaction applies to everything after it)
  -> prompt template fetched (its text is part of the key)
  -> library version read (unfiltered questions only)
  -> question embedded once, off the event loop (all-MiniLM-L6-v2)
  -> KNN in Valkey, filtered to the request's namespace
       hit  (similarity >= threshold, entry fresh)  -> stored answer + sources
       miss -> retrieval -> confidence cutoff -> context guard -> LLM -> output guard
              -> answer stored with the same vector -> returned
       bypass (cache unusable) -> same as miss, nothing stored
```

`app/services/qa/qa_service.py` holds the integration; `app/services/cache/`
holds the cache. Nothing outside those touches Valkey commands.

## Storage: Valkey Search

`valkey/valkey-bundle:9.2.1-alpine` (Valkey 9.2.1, valkey-search 1.3.0), pinned
by digest in `docker-compose.yml`. The `valkey` service replaced Redis for
everything: Celery and Langfuse queues and upload progress in db 0, the cache in
db 1 (`SEMANTIC_CACHE_URL`, defaulting to `MYREDIS_URL` on db 1). It keeps the
network alias `redis`, so existing `MYREDIS_URL` values work unchanged.
Eviction stays `noeviction`: Langfuse and Celery queues must never be evicted.
Snapshots every 60 s to the `valkey_data` volume.

One hash per entry, `docq:sc:{index}:e:{entry_id}`:

| Field | Type in the index | Content |
|---|---|---|
| `ns` | TAG | namespace (below) |
| `created` | NUMERIC | write time, epoch seconds |
| `embedding` | VECTOR HNSW, FLOAT32, COSINE | normalised question embedding |
| `data` | not indexed | JSON: question, answer, sources, tokens and cost avoided |

The index is `{SEMANTIC_CACHE_INDEX_NAME}_{embedding model}_{dimension}`, e.g.
`semantic_cache_idx_all-minilm-l6-v2_384`. The dimension is read from the
model, never hard-coded; a model change starts a new index and the old entries
simply expire. It is created on first use; two workers racing to create it is
harmless. Creating it over existing keys backfills them in the background, and a
lookup during backfill is a miss.

valkey-search reports COSINE as a **distance**, `1 - cosine similarity`
(checked: identical vectors 0.0, orthogonal 1.0). The store converts it; the
threshold compares similarity.

## What an entry can be reused for

The namespace hashes everything that changes the answer:

- LLM model, prompt text fingerprint, `top_k`, the document filter (sorted ids);
- the embedding model;
- the library version, for questions over all documents. The worker increments
  `docq:corpus_version` (db 0) whenever a document finishes processing, so an
  upload retires those answers at once instead of after the TTL. A filtered
  question keeps its entries: uploaded documents never change.
- a `scope`, today always `shared`. Documents have no owner, so every signed-in
  user sees the same library and a shared cache leaks nothing retrieval would
  not. When documents get owners, the scope must carry the user's visible set.

The query API is stateless (no conversation history), so there is no
conversation context for an answer to depend on.

Never stored: abstentions, guard-blocked answers, empty generations, and failed
generations (the API returns 503 for those instead of an answer).

## Threshold

`SEMANTIC_CACHE_THRESHOLD`, default `0.95`. Measured with
`scripts/bench_semantic_cache.py` on `evals/datasets/cache_bench.json`: 12
question/paraphrase pairs and 6 near-topic questions with different answers,
against the AWS decision guides PDF.

| Threshold | Paraphrases reused | Different questions wrongly reused |
|---|---|---|
| 0.95 | 0 / 12 | 0 / 6 |
| 0.90 | 3 / 12 | 0 / 6 |
| 0.85 | 7 / 12 | 0 / 6 |
| 0.80 | 9 / 12 | 0 / 6 |
| 0.75 | 11 / 12 | 0 / 6 |
| 0.65 | 11 / 12 | 1 / 6 |

The 0.95 and 0.80 rows are runs; the others are read off the similarities
those runs reported. Paraphrases scored 0.626 to 0.924; the near-topic controls
0.209 to 0.666. The
default stays at 0.95 because 18 questions are too few to move a setting whose
failure is a confident answer to a question nobody asked. Lowering it raises the
hit rate and the risk together.

To tune for a corpus: write pairs that should share an answer and controls that
should not, in the same format, then run the script inside the api container.
Every similarity is reported, hit or miss, so one run gives the whole curve.
Pick the highest threshold that still reuses the paraphrases you care about,
with margin above the highest control. A miss's response also reports the
nearest similarity (`stats.cache.similarity`), so production traffic can be
read the same way.

## Lifetime and invalidation

- **TTL** (`SEMANTIC_CACHE_TTL_SECONDS`, default 3600): each entry hash has its
  own `EXPIRE`, and expired keys leave the index. The age is checked again on
  read in case Valkey has not removed the key yet.
- **Library version**: as above.
- **Size cap** (`SEMANTIC_CACHE_MAX_ENTRIES`, default 200 per namespace): oldest
  first, tracked in a sorted set per namespace; expired members are pruned
  before counting.
- **One entry**: `DELETE /query/cache/{entry_id}`. A hit's response carries
  `stats.cache.entry_id`, so a wrong match can be removed.
- **One namespace**: `SemanticCache.clear_namespace`.
- **Everything**: `DELETE /query/cache` (the sidebar button) removes cache keys
  in the cache database only; counters stay.

## Failure handling

The cache is an optimisation, never a dependency. Each of these is logged as
`semantic cache bypassed` with a reason, counted, and the request runs the
normal pipeline:

| Failure | Result |
|---|---|
| Valkey unreachable, search error | bypass, nothing stored |
| Library version unreadable | bypass: a hit could predate the latest upload |
| Embedding fails | bypass |
| Write fails | the generated answer is returned; error counted |
| Counters unreadable | summary reports zeros |

Logs carry similarity, threshold, timings and the error type, never the
question or the answer. Failures of the pipeline itself are not swallowed.

## Consistency

- Two identical questions at once both miss, both generate, both store. The next
  lookup takes the closer (equally close) one. No lock: a duplicate entry costs
  ~6 KB, a lock would serialise every miss.
- An entry and its age record are written in one MULTI/EXEC.
- Invalidation racing a lookup can return the entry once more.
- Restart: the index definition and entries come back from the snapshot, which
  can lose up to 60 s of writes. Lost entries are only misses.

## Metrics

`GET /metrics` (Prometheus format, outside auth: counts and timings only):
`semantic_cache_hits_total`, `semantic_cache_misses_total`,
`semantic_cache_bypass_total{reason}`, `semantic_cache_errors_total{operation}`,
`semantic_cache_lookup_duration_seconds`,
`semantic_cache_embedding_duration_seconds`,
`semantic_cache_write_duration_seconds`, `semantic_cache_hit_ratio` (since the
process started). No label carries a question, user, namespace or key.
`GET /query/cache` keeps the cumulative counters and savings shown in the UI.

## Settings

| Setting | Default | |
|---|---|---|
| `SEMANTIC_CACHE_ENABLED` | `false` | |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | minimum cosine similarity for a hit |
| `SEMANTIC_CACHE_TTL_SECONDS` | `3600` | 0 = no expiry |
| `SEMANTIC_CACHE_MAX_ENTRIES` | `200` | per namespace, 0 = no cap |
| `SEMANTIC_CACHE_URL` | `MYREDIS_URL` on db 1 | |
| `SEMANTIC_CACHE_INDEX_NAME` | `semantic_cache_idx` | model and dimension are appended |

## Tests

```bash
uv run pytest                      # unit tests; Valkey tests skip
docker run -d --name docq-valkey-test -p 127.0.0.1:16379:6379 \
  valkey/valkey-bundle:9.2.1-alpine
VALKEY_TEST_URL=redis://127.0.0.1:16379 uv run pytest
```

`tests/test_valkey_integration.py` covers the index (creation, a creation race,
recreation over existing entries), distance-to-similarity, threshold, namespace
isolation, TTL, the size cap, invalidation, real MiniLM embeddings, the library
version and Celery's transport on Valkey. `tests/test_rag_cache_integration.py`
runs the QA service on real Valkey and real embeddings: first request runs RAG
and is stored, a paraphrase hits, a different question and a sub-threshold one
run RAG, scopes stay apart, a new library version is not reused, an unreachable
cache and a failing write still answer, a failed generation is not stored. The
tests remove only their own keys and index. CI runs them against a Valkey
service container.

## Performance

Measured on one laptop (RTX 4060, Ollama `llama3.2:1b` on GPU, MiniLM on CPU in
the api container), `scripts/bench_semantic_cache.py`, threshold 0.80:

| | median | p95 |
|---|---|---|
| Embedding the question | 8.8 ms | 11.6 ms |
| Valkey KNN search (15 entries) | 0.6 ms | 0.6 ms |
| RAG without the cache | 3,011 ms | 3,516 ms |
| Cache miss, end to end | 2,901 ms | 3,675 ms |
| **Cache hit, end to end** | **14.5 ms** | **32.4 ms** |

A miss adds the embedding, the search and the write, about 10 ms; the
difference between the miss and no-cache rows is LLM run-to-run variance, not
the cache. Valkey memory: the first entry allocated 2.09 MB (the index's vector
storage), each further entry about 5.7 KB. Hit rate is whatever the traffic
gives at the chosen threshold; see the table above.

## Amazon ElastiCache for Valkey

From the ElastiCache developer guide (search, search features and limits, and
the semantic caching guide):

- **Works as is**: the index schema, KNN with COSINE, per-entry EXPIRE, the
  store code (redis-py speaks the same commands).
- **Needs Valkey 9.0 or later**: 8.2 offers vector search only, and the guide
  says it has no tag or numeric queries; this design filters KNN by a TAG, so
  validate on 9.0+ (also the minimum for Serverless). 8.2 allows 10 indexes,
  9.0+ allows 1000.
- **Needs AWS configuration**: TLS (`rediss://`) and AUTH or IAM in
  `SEMANTIC_CACHE_URL`; ACLs for the `@search` command category; a node type
  other than data tiering.
- **Needs code changes for cluster mode**: cluster mode has db 0 only (set
  `SEMANTIC_CACHE_URL` to db 0; key prefixes already keep the cache apart), a
  cluster client, and hash tags so an entry and its namespace's age set share a
  slot for the MULTI/EXEC write.
- **Differs from local Docker**: managed snapshots instead of the volume;
  scaling can trigger a backfill that briefly lowers recall.

## Known limitations

- The retriever still embeds the question itself; sharing the cache's vector
  would mean changing every retriever's interface.
- The threshold evidence is 18 questions on one PDF.
- `semantic_cache_hit_ratio` is per process; with several API workers, use the
  hit and miss counters.
- `DELETE /query/cache` is open to any signed-in user; there are no roles.
