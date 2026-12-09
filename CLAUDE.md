# CLAUDE.md

Guidance for Claude Code (and any agent) working in this repository.

## Project overview

DocQ is a local-first document Q&A (RAG) platform: users upload PDFs, the system chunks
and embeds them, and answers questions against the retrieved context using a pluggable
LLM backend. It's designed so private documents never have to leave the local/self-hosted
stack.

## Architecture map

Services are defined in [docker-compose.yml](docker-compose.yml):

| Service | Role | Entry point |
|---|---|---|
| `api` | FastAPI app: upload, query, prompt-admin endpoints | [app/main.py](app/main.py) |
| `worker` | Celery worker: PDF parsing, chunking, embedding | [app/celery_app.py](app/celery_app.py), [app/services/processing.py](app/services/processing.py) |
| `db` | Postgres + pgvector, stores documents/chunks/embeddings | [app/db/models.py](app/db/models.py) |
| `valkey` | Celery broker/result backend, upload progress, Langfuse queues (db 0); semantic cache index (db 1). Network alias `redis`. `valkey-bundle` image for the search module; keep `noeviction` | [app/services/cache/store.py](app/services/cache/store.py) |
| `ollama` | Local LLM inference | [app/services/llm/ollama.py](app/services/llm/ollama.py) |
| `clickhouse`, `minio`, `langfuse-web`, `langfuse-worker` | Self-hosted Langfuse (tracing + prompt versioning) | [app/core/observability.py](app/core/observability.py) |
| `streamlit` | Chat UI + prompt admin panel + top-k slider | [frontend/app.py](frontend/app.py) |

Request flow: Streamlit → `POST /query` ([app/api/query.py](app/api/query.py)) →
`QAService.answer_question` ([app/services/qa/qa_service.py](app/services/qa/qa_service.py))
→ `HybridRetriever` (pgvector cosine search + BM25, fused, optional cross-encoder rerank —
[app/services/retrieval/hybrid.py](app/services/retrieval/hybrid.py)) → prompt built via
`PromptManager` → `LLMProvider.generate` → answer + sources returned, traced end-to-end in
Langfuse.

Ingestion flow: `POST /documents/upload` ([app/api/documents.py](app/api/documents.py)) →
SHA-256 dedup check ([app/services/document.py](app/services/document.py)) → Celery task →
chunk + embed → pgvector.

## Dev workflow

- Env files — each has a distinct purpose, don't merge or guess between them:
  - `.env` — used by `api`/`worker` containers (`env_file` in docker-compose).
  - `.env.frontend` — used by the `streamlit` container only.
  - `.env.dev`, `.env.local` — local overrides for running outside Docker; not read by compose.
  - `.env.example` — template/reference only, never contains real secrets.
- Run stack: `docker compose up` (add `-d` to detach). Bring up only infra for local dev:
  `docker compose up -d db valkey ollama`.
- Valkey integration tests (`tests/test_valkey_integration.py`, `tests/test_rag_cache_integration.py`)
  skip unless `VALKEY_TEST_URL` points at a `valkey-bundle` instance; CI provides one.
- Tests: `pytest` (currently just [tests/test_health.py](tests/test_health.py) — thin coverage,
  don't assume behavior is tested elsewhere unless you check).
- Lint: `ruff check .`

## Configuration

`.env*` files are gitignored (including `.env.example`), so settings are documented here.
All are read by `Settings` in [app/config.py](app/config.py); env var names are the
uppercased field names.

| Setting | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` \| `openai` \| `bedrock` |
| `RETRIEVER` | *(unset)* | `vector` \| `hybrid` \| `chroma` — **must be set**, see rough edges below |
| `OLLAMA_HOST` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:1b` | Local inference |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o-mini` | OpenAI backend |
| `BEDROCK_MODEL_ID` | `anthropic.claude-sonnet-4-5-20250929-v1:0` | Model for the bedrock backend |
| `BEDROCK_REGION` | `us-east-1` | AWS region |
| `BEDROCK_ENDPOINT_URL` | *(unset)* | Set to `http://bedrock-shim:8100` to run the bedrock provider against local Ollama. Leave unset against real AWS so boto3 uses its default credential chain. |
| `BEDROCK_ACCESS_KEY` / `BEDROCK_SECRET_KEY` | — | Only used when `BEDROCK_ENDPOINT_URL` is set |
| `CHROMA_HOST` / `CHROMA_PORT` | `chroma` / `8000` | Chroma server, used when `RETRIEVER=chroma` |
| `CHROMA_ENABLED` | `false` | Mirror ingested chunks into Chroma. Must be on for `RETRIEVER=chroma` to see new documents. |
| `RERANKER_MODEL` | *(unset)* | Enables cross-encoder reranking when set |
| `COLBERT_URL` | `http://colbert-reranker:8200` | ColBERT reranking sidecar |
| `COHERE_API_KEY` | *(unset)* | Required only for the `cohere` eval config |
| `EVAL_OLLAMA_MODEL` / `EVAL_OLLAMA_HOST` | falls back to `OLLAMA_*` | Judge model for Ragas/DeepEval |
| `PROMPT_SOURCE` | `file` | `file` \| `langfuse` |
| `LANGFUSE_*` | — | Tracing + prompt versioning |
| `GUARDRAILS_ENABLED` | `true` | Turns all three guards off together: input, retrieved context, output |
| `MAX_QUERY_CHARS` | `2000` | Input guard length cap |
| `MYREDIS_URL` | `redis://:mystrongpassword@redis:6379/0` | Celery, progress, library version (`docq:corpus_version`) |
| `SEMANTIC_CACHE_ENABLED` | `false` | Semantic answer cache, see [docs/semantic-cache.md](docs/semantic-cache.md) |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Minimum cosine similarity for a hit |
| `SEMANTIC_CACHE_TTL_SECONDS` / `SEMANTIC_CACHE_MAX_ENTRIES` | `3600` / `200` | Per entry / per namespace; 0 disables |
| `SEMANTIC_CACHE_URL` | `MYREDIS_URL` on db 1 | Valkey with the search module |
| `SEMANTIC_CACHE_INDEX_NAME` | `semantic_cache_idx` | Embedding model and dimension are appended |
| `LLM_INPUT_PRICE_PER_MTOK` / `LLM_OUTPUT_PRICE_PER_MTOK` | `0` / `0` | Per **million** tokens. Only used for hosted providers; left at 0 a hosted model reports cost as unknown rather than as zero. |

## Evaluation

Retrieval is measured before generation, so a bad answer can be attributed to the
right cause: missing context is a retrieval problem, not a generation one.

```bash
python -m evals.cli generate --per-doc 4 --model mistral:latest  # build a golden set
python -m evals.cli inspect                                       # summarize it
python -m evals.cli run --configs hybrid-pool-only,hybrid-minilm,hybrid-bge
```

- Golden set lives at [evals/datasets/golden.json](evals/datasets/golden.json) and is
  tracked; `data/` and `uploads/` stay ignored. Items carry `relevant_chunk_ids`,
  without which IR metrics cannot be computed.
- Generation rejects questions that lift 3-word phrases from their source chunk.
  Such questions are trivially found by keyword search, so they hide whether a
  reranker helps.
- `hybrid-pool-only` is the control for reranker lift, not `hybrid-baseline`: hybrid
  normalizes fusion scores over the candidates it fetched, so the two differ even with
  no reranking.
- Reports mark a difference inconclusive when the bootstrap interval spans zero. Below
  ~30 questions nearly everything will be.
- Configs needing a network service (`cohere`, `colbert`, the query transforms) are
  skipped unless `--allow-network` is passed.

## Conventions used in this codebase

- **Logging**: always via `app.core.logging.get_logger(__name__)` (structlog), not bare
  `print`/`logging.getLogger`.
- **Tracing**: LLM- and retrieval-facing methods are wrapped with Langfuse's `@observe`
  decorator; LLM calls specifically use `langfuse.start_as_current_observation(as_type="generation", ...)`
  so token usage/cost show up in Langfuse (see `QAService._call_llm`). Follow this shape for
  any new LLM-calling code rather than inventing a new tracing pattern.
- **Prompts**: YAML files in [app/prompts/](app/prompts/) with `name`/`version`/`description`/`prompt`
  keys, loaded through `PromptManager` ([app/services/qa/prompt_manager.py](app/services/qa/prompt_manager.py)),
  which supports dual-source loading (local file vs. Langfuse-hosted, chosen by
  `settings.prompt_source`) plus HMAC-signed caching. Don't bypass this to load prompts ad hoc.
- **Pluggable backends**: retriever and LLM provider are selected via factory functions in
  [app/dependencies.py](app/dependencies.py) keyed off `settings.retriever` / `settings.llm_provider`.
  New retrievers implement `RetrieverProtocol` ([app/services/retrieval/base.py](app/services/retrieval/base.py));
  new LLM backends implement `LLMProvider` ([app/services/llm/base.py](app/services/llm/base.py)).
  Add new backends as a new module + a new branch in the relevant `get_*` factory — don't
  restructure the factory pattern itself without discussing it first.

## Known rough edges (flag, don't silently "fix" unless asked)

- `settings.retriever` defaults to `None` ([app/config.py](app/config.py)) but
  `app/dependencies.py` calls `.lower()` on it unconditionally — will raise `AttributeError`
  unless `RETRIEVER` is set in the active env file.
- `app/services/qa/prompt_service.py` and `qa_service.py` both wrap `PromptManager`
  independently; `app/services/qa/service_old.py` (305 lines) looks like dead code left over
  from a prior version.
- `app/main.py`'s request-id middleware calls `call_next(req)` without `await` — likely a bug,
  not an intentional pattern.
- The project's portfolio page describes a superset architecture (ChromaDB, DeepEval, NeMo
  Guardrails, FastMCP, AWS Bedrock, Pydantic AI) that is **not yet implemented** in this repo.
  Don't assume any of those exist — grep before referencing or building on top of them.

## Rules — this repo

- Never touch `.venv/`, `hf_cache/`, or `uploads/` — these are local caches/runtime data, not
  source.
- Never print, log, or commit the contents of any `.env*` file.
- Treat `pgdata`, `clickhouse_data`, and `minio_data` Docker volumes as production-like data —
  destructive operations (`docker compose down -v`, manual `DROP`/`TRUNCATE`) require explicit
  user confirmation first.
- `.env.example` is **gitignored** here. Changes to it are local-only and reach nobody else —
  if a new setting matters, document it in this file or the README instead.

## Rules — all repos in this account

Standing decisions. Not defaults to weigh — they hold until the user changes them.

**Decide, don't ask.** Pick the best option and proceed; branch locally and work there. State
the choice and the assumption in your report. Stop and ask **only** for: deleting a repo,
branch, or file; anything destroying history or uncommitted work; irreversible external
disclosure. When creating a remote, default private.

**Never destroy.** Archive or unpin, never delete. No force-push to a shared branch, no
`reset --hard` over uncommitted work, no rewriting published history.

**Commit identity** is `bilawalaziz` / `23324237+bilawalaziz@users.noreply.github.com`, set
**per-repo, never `--global`**. **Never write a `Co-Authored-By: Claude` trailer** — 74 such
commits were stripped across four repos on 2026-07-28 and all four force-pushed; merged PRs
still point at dead SHAs.

**Commit early, and keep every commit green.** Commit as soon as a coherent unit works. Green
at *every* point on the branch, not by its end — never commit a broken intermediate to fix in
the next commit. Suite and linter before **each** commit, not before the PR. A message
describing work the code doesn't do yet is a broken commit even if tests pass. If tests fail,
say so with the output; never report an unfinished step as done.

**Reproduce CI locally before pushing.** A red remote after a push is a rule violation, not bad
luck. This repo's [CI](.github/workflows/) is:

```bash
uv sync --all-extras --dev
uv run ruff check .
uv run pytest
```

(`.venv/bin/python -m pytest` also works — ~545 tests, ~45s. Langfuse span-export errors in the
output are the local stack being down, not test failures.)

**Diverge, never overwrite.** Any chance of mismatch → branch off and continue there. Never
resolve a conflict by discarding the other side. Suspect drift → diff local against remote
first; **local is the source of truth** on this machine. Keep the divergent branch and report
what diverged.

**PR flow.** One PR per repo, never straight to `main`. **Merge commits, not squash**, so the
split history survives. Merge this repo **before** the portfolio page describing it — the site
documents what the code contains. Branch off `main` after the previous merge, never a stale base.

**If a page claims more than the code does, build it** — don't strip the claim. Genuinely
unbuilt work goes in an explicit "Planned" section plus a tracked task.

**Untracked scratch files** in the working tree (`TODO.md`, `runit.py`, `error.md`, …) are the
user's own work. Leave them; never commit them.
