# DocQ

Local-first Q&A over your own PDFs. Documents are parsed, chunked and embedded
locally and answered with a pluggable LLM, so nothing has to leave the machine.
Retrieval quality is measured separately from answer quality, so a bad answer can
be traced to retrieval or to generation.

## Quick start

```bash
docker compose up -d
```

| Service | URL |
|---|---|
| Streamlit UI | <http://localhost:8501> |
| API docs | <http://localhost:8000/docs> |

Upload a PDF in the sidebar, wait for it to finish processing, then ask a question.
Settings are listed in [CLAUDE.md](CLAUDE.md#configuration).

![An answer with relevance, timing, cost and sources](docs/images/answer.png)

<details>
<summary>More screens: cache hit, sign-in, document library</summary>

![A cache hit with request detail expanded](docs/images/cache-hit.png)
![Keycloak sign-in page](docs/images/sign-in.png)
![Document library tab](docs/images/library.png)

</details>

## How a question is answered

```text
input guard            length, injection, PII redaction
semantic cache         optional; answers a paraphrase from a stored answer
hybrid retrieval       pgvector cosine + BM25, fused; optional cross-encoder rerank
confidence cutoff      drops weak chunks; abstains when nothing is relevant
context guard          neutralises and fences injection in retrieved text
prompt                 versioned YAML, local or Langfuse
LLM                    Ollama, OpenAI or Bedrock
output guard           PII and prompt leaks
answer + stats         sources, relevance, timings, tokens, cost
```

- The guards run locally, with no moderation API. The context guard matters
  most: anyone can write a PDF, and its text lands in the prompt. An email in a
  question, or an injection string quoted in a document, is redacted rather
  than blocked, so the document can still be asked about.
- Ingestion runs on a Celery worker: PDF → SHA-256 dedup → chunk → embed → pgvector.
- Each answer reports relevance (top, mean, min, spread), per-stage timings,
  tokens, cost, guard actions, the cutoff's decisions and the cache result.

### Cost

| Basis | Meaning |
|---|---|
| `local` | Self-hosted model, $0 per token. Also reports `cloud_equivalent`: what the same model would cost on Amazon Bedrock |
| `priced` | Hosted model, priced with `LLM_INPUT_PRICE_PER_MTOK` / `LLM_OUTPUT_PRICE_PER_MTOK` |
| `unknown` | Hosted model with no rate set; shown as `n/a`, never $0 |
| `langfuse` | Langfuse's own figure, which the UI fills in once the trace is ingested |

### Estimate before asking

`POST /query/estimate` (the UI's **Estimate time and cost** button) runs every stage
except the model call: input guard, cache lookup, retrieval, cutoff and prompt
rendering. It returns the path the question would take (`generate`, `cache_hit`,
`abstain`, `no_results`, `blocked`) with time, tokens and cost.

- Input tokens come from the real prompt. Answer length and the model's speed
  (prompt and answer ms per token) come from its last 200 answers, kept in Valkey.
- Time and answer tokens are a range covering 8 in 10 answers. Model load time is
  left out, so one cold start does not skew the rate.
- Lookups made to estimate do not count towards the cache hit rate.
- While an answer is generated, the UI shows progress against the estimate.

Median error over 20 questions with `llama3.2:1b`, after 10 answers of history:
input tokens 2.5%, cost 5–9% (the prompt dominates it), time about 40%, because
answers ran from 40 to 450 tokens.

### Confidence cutoff

Scores are normalised within each result set, so the best chunk always scores 1.0.
Each chunk therefore also carries `relevance`: the cross-encoder's probability, or
the raw cosine without a reranker. The cutoff reads `relevance`:

| Setting | Default | Effect |
|---|---|---|
| `CONFIDENCE_RELATIVE_FLOOR` | `0.1` | Drops chunks far below the best one; never empties the result |
| `CONFIDENCE_MIN_RELEVANCE` | `0.0` (off) | Absolute bar. Below it, the service abstains, with no prompt and no generation |

Calibrate the absolute bar on your own corpus with
`python -m evals.cli cutoff`. On this repo's 68-question golden set (MiniLM reranker, `top_k=5`), recall holds
up to 0.5 and breaks at 0.8. At 0.5 a quarter of chunks are dropped (20,004 prompt
tokens saved) with no false abstentions. A 13-question set had put the cliff at
0.98: small sets can only miss failures, so they make the threshold look safer
than it is.

### Semantic cache

Set `SEMANTIC_CACHE_ENABLED=true`. Questions are embedded and matched by cosine
in a Valkey Search HNSW index, so a hit skips retrieval and generation (14.5 ms
median against about 3 s).

- `SEMANTIC_CACHE_THRESHOLD` defaults to `0.95` (near-paraphrase). 0.80 reused 9
  of 12 paraphrases and none of 6 near-topic controls. See
  [docs/semantic-cache.md](docs/semantic-cache.md).
- Entries are namespaced by model, prompt, `top_k`, document filter, embedding
  model and library version, so a prompt edit or an upload retires stale answers.
- Only clean answers are stored. The UI shows which question a hit reused.
- Each entry expires after `SEMANTIC_CACHE_TTL_SECONDS` (one hour), with at most
  `SEMANTIC_CACHE_MAX_ENTRIES` (200) per namespace. Any cache failure falls back
  to the normal pipeline.
- `GET /query/cache` reports hits, tokens and dollars avoided. `DELETE /query/cache`
  clears it, and `DELETE /query/cache/{entry_id}` drops one wrong match. Metrics
  are at `GET /metrics`.

## Backends

| Layer | Options |
|---|---|
| Retriever | `hybrid` (vector + BM25), `vector`, `chroma` |
| Reranker | MiniLM, bge-reranker, ColBERT (sidecar), Cohere |
| LLM | Ollama, OpenAI, AWS Bedrock |
| Query transform | HyDE, multi-query with reciprocal rank fusion |
| Prompts | Local YAML or Langfuse, versioned and cached |

- `BEDROCK_ENDPOINT_URL` points the real `boto3` client at `bedrock-shim`, which
  serves the Converse API from Ollama, so the Bedrock path runs locally unchanged.
- ColBERT runs as a sidecar because `pylate` pins an older `sentence-transformers`.

## Tracing

Each question is one Langfuse trace:

```text
answer-query                  root: question in, answer out
└─ run-rag-pipeline           chain
   ├─ input-guard             guardrail (WARNING when it acts)
   ├─ embed-question          embedding    (semantic cache on)
   ├─ lookup-semantic-cache   retriever    (semantic cache on)
   ├─ retrieve-context        retriever
   ├─ apply-confidence-cutoff span
   ├─ context-guard           guardrail
   ├─ generate-answer         generation: prompt, usage, cost, time to first token
   ├─ output-guard            guardrail
   └─ store-in-semantic-cache span
```

Uploads are `ingest-document` traces. Traces carry the user's `sub`, a session from
`X-Session-Id`, and `LANGFUSE_TRACING_ENVIRONMENT`. Emails, card numbers and phone
numbers are redacted from everything sent, even with guardrails off.

A local model is costed at its Bedrock on-demand price (us-east-1): Llama 3.2 1B at
$0.10 per million tokens, 3.2 3B at $0.15, 3.1 8B at $0.22. The trace labels the
figure `cloud-equivalent`.

| Score | Type | Meaning |
|---|---|---|
| `retrieval_top_relevance` | numeric | Best chunk relevance; low means the library likely lacks the answer |
| `cache_hit` | boolean | Answered from the semantic cache |
| `guardrail_triggered` | boolean | A guard acted |
| `returned_sources` | boolean | Passages came back and nothing was blocked |
| `topic` | categorical | Nearest `TRACE_TOPICS` label by embedding, or `other` |
| `user_feedback` | boolean | Thumbs up or down in the UI (`POST /query/feedback`) |

`TRACE_TOPICS` takes comma-separated labels. A hint in brackets helps matching
and is not recorded, so `containers (ECS, EKS)` is recorded as `containers`. A
Langfuse dashboard, "DocQ RAG: quality, latency and cost", charts these alongside
cost, time to first token and per-step latency.

Tracing is on once `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` are set.

## Authentication

Off by default. With `AUTH_ENABLED=true`, every endpoint except `/health` and
`/config` needs an `Authorization: Bearer <access token>` header; otherwise the
response is a `401`. Tokens are RS256-verified against the provider's keys, and
ID tokens are refused.

| `AUTH_PROVIDER` | Settings |
|---|---|
| `oidc` | `OIDC_ISSUER`, `OIDC_JWKS_URL`, `OIDC_AUDIENCE` (default `docq-api`) |
| `cognito` | `COGNITO_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_APP_CLIENT_ID` |

The UI signs in with authorization code + PKCE as a public client
([frontend/oidc_login.py](frontend/oidc_login.py)). Tokens stay on the server, in
the page's session, so a refresh signs in again quietly (`prompt=none`) while the
provider's session lasts. Set `OIDC_END_SESSION_URL` so Sign out ends that session
too; without it Sign out covers only the open page. Locally the provider is Keycloak
(`--profile auth`, realm in [keycloak/docq-realm.json](keycloak/docq-realm.json)), and
`--profile tls` adds local HTTPS through Caddy. Cognito works with the same UI and
API. Verified against the local Keycloak; not yet run against a live Cognito pool.
The MCP server sends no token yet, so it needs auth off.

## MCP server

`mcp_server/` exposes the corpus to MCP clients such as Claude Desktop and Claude Code:

| Tool | Returns |
|---|---|
| `list_documents` | Ids, filenames, status |
| `search_documents` | Full passages, no generation (recommended for model clients) |
| `ask_documents` | DocQ's own cited answer |
| `describe_retrieval_config` | Retriever, reranker and model in use |

Run it with `python -m mcp_server.server` and `DOCQ_API_URL` pointing at the API.

## Evaluation

```bash
python -m evals.cli run --configs hybrid-pool-only,hybrid-minilm,hybrid-bge
```

Retrieval is scored without an LLM: recall@k, precision@k, nDCG@k, MRR and
hit-rate, with paired per-query comparisons and bootstrap intervals. On the
68-question set:

| config | recall@5 | nDCG@5 | MRR | latency | nDCG@5 vs pool-only |
|---|---|---|---|---|---|
| hybrid-pool-only | 0.897 | 0.799 | 0.766 | 40 ms | baseline |
| hybrid-minilm | 0.882 | 0.859 | 0.853 | 96 ms | +0.060 [+0.011, +0.111] |
| hybrid-bge | 0.882 | 0.841 | 0.829 | 516 ms | +0.043 [−0.011, +0.094], inconclusive |

The MiniLM reranker earns its 56 ms. BGE costs nine times as much and can't be
shown to help.

- The baseline is `hybrid-pool-only`, so the reranker is credited only for reordering.
- Every config sees the same candidate pool.
- A difference whose interval spans zero is marked inconclusive.
- `--track` logs each comparison to MLflow, with the interval next to each delta.
- The golden set records chunk ids. It rejects questions that copy 3-word phrases
  from their source or point back at "the passage". It was also reviewed by hand
  (`generator.review` in the dataset).
- Answers are also scored against reference answers with ROUGE-1/2/L and BERTScore
  (MiniLM, unrescaled, so comparable between runs only), from
  `evals/text_metrics.py`. Ragas (`scripts/evaluate.py`) and trace scoring
  (`scripts/score_traces.py`) judge with local Ollama.

## Development

```bash
uv sync
uv run ruff check .
uv run pytest
```

| Path | |
|---|---|
| `app/api/` | FastAPI routes |
| `app/services/retrieval/` | Retrievers, reranking, query transforms |
| `app/services/qa/` | QA service, prompts, confidence cutoff, topics |
| `app/services/guardrails/` | Input, context and output guards |
| `mcp_server/` | MCP server |
| `evals/` | Retrieval metrics, golden set, A/B harness |
| `scripts/` | Answer-quality evaluation and trace scoring |
| `bedrock_shim/`, `colbert_reranker/` | Sidecar services |
| `frontend/` | Streamlit UI |
