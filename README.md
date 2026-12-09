# DocQ

Local-first document Q&A over your own PDFs. Documents are parsed, chunked and
embedded locally, then answered against with a pluggable LLM backend — nothing has
to leave the machine.

The part worth looking at is the **evaluation pipeline**: retrieval quality is
measured on its own, before answer quality, so you can tell whether a bad answer
came from bad retrieval or bad generation.

## Quick start

```bash
cp .env.example .env          # then set RETRIEVER=hybrid
docker compose up -d
```

| Service | URL |
|---|---|
| Streamlit UI | <http://localhost:8501> |
| API docs | <http://localhost:8000/docs> |
| Langfuse | <http://localhost:3000> |

Upload a PDF in the sidebar, wait for it to finish processing, then ask a question.

## Screenshots

An answer with its relevance, time, cost and the passages it came from:

![An answer with relevance, timing, cost and sources](docs/images/answer.png)

The same question again, answered from the semantic cache in 22 ms. The reused
question and its similarity are shown above the answer; the request detail shows
where the time went:

![A cache hit with request detail expanded](docs/images/cache-hit.png)

<details>
<summary>Sign-in (Keycloak, with <code>AUTH_ENABLED=true</code>) and the document library</summary>

![Keycloak sign-in page](docs/images/sign-in.png)

![Document library tab](docs/images/library.png)

</details>

## How a question is answered

```text
question
   ↓
input guard               length, injection, PII redaction — before embedding
   ↓
semantic cache            optional, answers a paraphrase from the last answer
   ↓
hybrid retrieval          pgvector cosine + BM25, min-max fused
   ↓
cross-encoder rerank      optional, reorders the candidate pool
   ↓
confidence cutoff         drops weak chunks; abstains when nothing is relevant
   ↓
context guard             injection in retrieved text, neutralised and fenced
   ↓
prompt assembly           versioned YAML, local file or Langfuse
   ↓
LLM                       Ollama, OpenAI or Bedrock
   ↓
output guard              PII, prompt leak — the corpus is the likely PII source
   ↓
answer + stats            cited sources, relevance, timings, cost
```

All three guards run locally, with no call to a moderation API: shipping the text
of a private document elsewhere to have it checked would defeat the point.

**The three layers guard different things.** The input guard screens the question,
which is the attack everyone thinks of and the least likely one here. The context
guard screens retrieved text, which is the vector a RAG system actually has — the
question comes from someone who wants an answer, but a PDF can be written by
anyone and lands in the same prompt as the instructions. The output guard screens
the answer for PII and for the model reciting its own prompt back.

Two guards redact rather than block, for the same reason in both cases. Someone
pasting an email address into a question is asking a legitimate question badly,
not attacking the system. And a document containing "ignore all previous
instructions" is very often a security report that quotes injection strings —
blocking would make every question about that document a refusal while protecting
nothing extra, so the span is rewritten and the rest of the chunk stays
answerable. Retrieved text is additionally fenced in `<document_excerpt>` tags,
with any closing tag inside the text broken up so a document cannot end the fence
early.

Ingestion runs separately on a Celery worker: PDF → SHA-256 dedup → chunk → embed
→ pgvector (and Chroma, if enabled).

## What you get back with an answer

Every answer carries the numbers needed to judge it, shown in the Streamlit UI
as a metric row with a breakdown underneath:

| | |
|---|---|
| Relevance | top, mean and min chunk score, plus the spread |
| Timings | input guard, cache lookup, retrieval, cutoff, context guard, generation, output guard, total |
| Tokens | input and output, from the provider's own usage report |
| Cost | see below |
| Guards | anything the three guards acted on, per request |
| Confidence | chunks considered, kept and dropped, and whether it abstained |
| Cache | hit or miss, and what a hit avoided |

**The spread is worth as much as the top score.** Five chunks all at 0.8 means
retrieval found a consistent seam; 0.9 down to 0.1 means most of the context is
padding the prompt without contributing to the answer, and `top_k` is too high.

**Cost has four states and they are kept distinct.** `local` is $0.00 because a
self-hosted model has no per-token price — not the same as free, since the
hardware and power are real, but nothing is billed per token. `priced` is
arithmetic on token counts using `LLM_INPUT_PRICE_PER_MTOK` and
`LLM_OUTPUT_PRICE_PER_MTOK`, quoted per million tokens as every vendor does.
`unknown` is a hosted model with no rate configured, reported as `n/a` and never
as $0.00 — showing a billed request as free is worse than showing nothing.
Rates are configuration rather than a table in the source, because vendor pricing
changes without warning and a stale constant that reads as authoritative is
harder to notice than a missing one.

`langfuse` is the fourth: Langfuse computes cost server-side from its own model
catalogue and writes it onto the trace, which is the number the dashboards bill
against. It cannot be part of the answer, because the figure only exists after
the trace has been ingested and costed — blocking a chat response on that round
trip would buy latency for a value that is usually still null on the first ask.

So the UI shows the estimate immediately and **upgrades it in place** once
Langfuse has a figure, polling `GET /query/cost/{trace_id}` every three seconds
for about a minute. The poll lives in a Streamlit fragment, which reruns itself
without re-running the page, so the answer above is neither re-fetched nor
re-rendered while it waits. Three outcomes end the polling: a cost arrives, the
model turns out to be unpriced (waiting will not fix that), or the budget runs
out and the estimate stands. A request that simply fails spends an attempt
rather than counting as "no cost" — a briefly unreachable Langfuse is not a
verdict.

Note that Langfuse has no price for a self-hosted model unless you define a
custom model price there, so for the default local setup the `local` basis is
the more informative of the two.

## Two ways not to pay for an answer

Generation is where a request spends its money. Retrieval reads a database;
the model is billed per token, and every chunk that reaches the prompt is paid
for whether or not it contributed. Two stages act on that, and both report what
they did.

### Score is not relevance

Both stages need to know whether a chunk is *any good*, and until recently
nothing in this codebase could say. Every retriever min-max normalises its
scores over the candidates it happened to fetch, and so did the cross-encoder
reranker — which means the best chunk scores 1.0 whether the model rated it
highly or rejected it outright.

Measured against `cross-encoder/ms-marco-MiniLM-L-6-v2`, asking *"What is the
parental leave policy?"* of a corpus that contains it: the passage stating the
policy scores **+2.086**, a tangentially related one **-4.437**, and unrelated
passages cluster at **-11.3**. Now ask something the corpus cannot answer —
every candidate lands at -11.3, and after normalisation the best of them is
*still* reported at 1.0. The score claims total confidence in a chunk the model
considers irrelevant.

So `ChunkResult` carries two figures. `score` ranks chunks within one response
and is what the UI shows as rank. `relevance` is absolute and comparable across
queries: the cross-encoder's calibrated probability where a reranker ran, the
raw cosine otherwise, and `None` where no absolute signal exists — which means
*unknown*, never zero.

### Confidence cutoff

`app/services/qa/confidence.py` reads `relevance` and drops what falls below the
bar. There are two bars because they fail in different directions:

| | |
|---|---|
| `CONFIDENCE_RELATIVE_FLOOR` | a fraction of the best chunk's relevance — "is this still in the same league as the best one?" Scale-free, so it is safe on either signal, and it cannot empty the result set. Defaults to `0.1`. |
| `CONFIDENCE_MIN_RELEVANCE` | an absolute bar — "is anything here relevant at all?" This is the one that enables abstention. Defaults to `0.0`, off. |

When nothing clears the absolute floor the service **abstains**: no prompt is
assembled and no generation is billed. Asking a model to answer from passages
retrieval has already judged irrelevant buys a hallucination at full price. An
abstention returns no sources either — citing passages just declared irrelevant
would invite the reader to treat them as an answer.

A chunk with no relevance is always kept. Unknown is not zero, and a filter that
read absence as irrelevance could silently empty a working retriever.

The absolute floor ships off because the right value depends on the corpus and
on whether a reranker is running; the two signals are on different scales.
Calibrate it against the golden set rather than guessing:

```bash
python -m evals.cli cutoff --config hybrid-minilm
```

It sweeps thresholds and prints, for each, how many chunks were dropped, how
many prompt tokens that saves, and how much recall it costs — measured against
what retrieval actually returned, since the cutoff cannot be blamed for a chunk
retrieval never fetched. The column that decides usability is `false`: queries
where retrieval **did** find a relevant chunk and the cutoff threw it away. Any
value above zero is a regression, not a saving. The recommendation is the
highest threshold with no false abstentions that holds recall, or an explicit
"leave it at 0.0" when no threshold clears both bars.

#### What the sweep said here

Run against this repo's golden set — 68 labelled queries over 295 chunks in 4
documents — at `top_k=5` with the MiniLM cross-encoder:

| threshold | kept | dropped | recall | false abstentions | prompt tokens saved |
|---|---|---|---|---|---|
| 0.00 | 340 | 0 | 1.000 | 0 | 0 |
| 0.10 | 287 | 53 | 1.000 | 0 | 12,804 |
| 0.50 | 257 | 83 | 1.000 | 0 | 20,004 |
| 0.80 | 220 | 120 | **0.984** | **1** | 30,063 |
| 0.95 | 180 | 160 | 0.984 | 1 | 39,614 |
| 0.99 | 104 | 236 | 0.869 | 6 | 63,833 |

Recall is intact at 0.5 and breaks at 0.8, so **this deployment runs 0.5** — a
quarter of the retrieved chunks dropped before they are paid for, and no query
where retrieval found a relevant chunk loses it.

##### Why the golden set had to grow first

The same sweep was run earlier against a 13-query set. It put the cliff at 0.98
and recommended 0.95; the value chosen then was 0.9, one step back from what
looked like the edge. **On 68 queries the real cliff is 0.8, so 0.9 was above
it** — it would have discarded a chunk retrieval had correctly found, in the one
case out of 68 that the smaller set happened not to contain.

That is the argument for the sample size, and it is stronger than "the estimate
was noisy". A small labelled set does not scatter the answer symmetrically
around the truth. It systematically flatters the threshold, because a false
abstention can only be observed on a query that is *in* the set: every query you
did not write is a failure you cannot see, so the measured cliff sits at or
above the real one and never below it. Calibrating on 13 queries was not a
rougher version of calibrating on 68; it was biased towards the unsafe side.
`evals.cli inspect` warns below 30 items for the same reason.

Two things this sweep still cannot tell you. Every golden query is answerable
from the corpus, so the `abstain` column only ever counts *mistakes* — it says
nothing about whether the cutoff correctly abstains on a question the corpus
cannot answer, which is the behaviour the feature exists for. And a threshold
measured with a reranker does not transfer to one without: `relevance` is a
calibrated probability in the first case and a raw cosine in the second.

`CONFIDENCE_MIN_RELEVANCE` therefore still **ships at `0.0`**. A number fitted to
four documents is a setting for this deployment, not a default for anyone
else's; set it in your own environment after running the sweep against your own
corpus.

### Semantic cache

Off by default; set `SEMANTIC_CACHE_ENABLED=true`.

An exact-match cache on question text almost never fires here: *"what is the
parental leave policy"* and *"how much parental leave do I get"* are the same
request and share no useful key. This one embeds the question and matches on
cosine, so a hit skips retrieval **and** generation.

The risk runs the opposite way from a normal cache. A wrong hit does not serve
stale data, it serves a confidently-worded answer to a question nobody asked,
and the user has no way to tell. Four things hold that down:

- **`SEMANTIC_CACHE_THRESHOLD`**, default `0.95`. On all-MiniLM-L6-v2 that is
  near-paraphrase: in a measured set of 12 paraphrase pairs none reached it, and
  0.80 reused 9 of 12 with none of 6 near-topic controls (see
  [docs/semantic-cache.md](docs/semantic-cache.md) for the curve and how to tune).
- **Namespacing on everything that changes the answer** — the LLM, the prompt
  text, `top_k`, the document filter, the embedding model and, for questions
  over all documents, the library version, which every finished upload bumps.
  Editing a prompt or uploading a document retires the affected answers at once.
- **`SEMANTIC_CACHE_TTL_SECONDS`**, default one hour, per entry.
- **The match is shown.** The UI names the question it reused and how similar it
  was, above the answer rather than buried in the stats.

Only clean answers are stored. An abstention, a guard-blocked response and an
empty generation are returned without being cached, and a failed generation is
a 503 rather than an answer — caching a refusal would keep refusing for the rest
of the TTL, even after the missing document is uploaded.

Entries live in Valkey (`valkey/valkey-bundle`, which replaced Redis for the
whole stack) under a valkey-search HNSW index, so every worker shares one cache
and a lookup is a single KNN query: 0.6 ms measured, and a hit answers in
14.5 ms median against 3 s for the full pipeline. Entries are capped at
`SEMANTIC_CACHE_MAX_ENTRIES` (default 200) per namespace, oldest first. Any
cache failure is a logged, counted bypass to the normal pipeline, because a
cache that raises turns a latency optimisation into an outage. Metrics are at
`GET /metrics`.

`GET /query/cache` reports the cumulative effect, also shown in the sidebar:

```json
{"hits": 12, "misses": 40, "hit_rate": 0.23,
 "tokens_avoided": 18400, "usd_avoided": 0.0412,
 "priced_hits": 12, "unpriced_hits": 0}
```

Savings are recorded per entry at write time rather than assumed from a flat
rate, so the figure stays honest when the model or its pricing changes
mid-cache. Hits on a self-hosted model save tokens and latency but no money;
those are counted separately rather than reported as a $0 saving. `DELETE
/query/cache` drops the entries and keeps the counters, so the hit rate stays
comparable across a corpus reload; `DELETE /query/cache/{entry_id}` drops one
wrong match, whose id a hit's stats carry.

## Pluggable backends

Everything below is selected by environment variable; see `CLAUDE.md` for the full
settings table.

| Layer | Options |
|---|---|
| Retriever | `hybrid` (vector + BM25), `vector`, `chroma` |
| Reranker | MiniLM, bge-reranker, ColBERT (sidecar), Cohere |
| LLM | Ollama, OpenAI, AWS Bedrock |
| Query transform | HyDE, multi-query with reciprocal rank fusion |
| Prompts | Local YAML or Langfuse-hosted, with versioning and caching |

Two of these are worth explaining:

**Bedrock against local Ollama.** `BEDROCK_ENDPOINT_URL` points the real `boto3`
client at the `bedrock-shim` service, which implements the Bedrock Runtime Converse
API on top of Ollama. The production code path — SigV4, the Converse wire format,
everything — runs unchanged in development; only the endpoint differs.

**ColBERT in its own container.** `pylate` pins `sentence-transformers==5.3.0` while
the app needs `>=5.4.1` for its embedding model and cross-encoder. Rather than
downgrade the core retrieval path, ColBERT runs as a sidecar with its own pinned
dependencies and is called over HTTP.

## Authentication

Off by default. With `AUTH_ENABLED=true`, the document, query, search and prompt
endpoints require an `Authorization: Bearer <token>` header carrying an **access
token**; `/health` and `/config` stay open. A missing or rejected token gets a
`401` with `WWW-Authenticate: Bearer`. With auth on, `/query` traces are filed in
Langfuse under the token's `sub` rather than a client-supplied header.

The API depends on a `TokenVerifier` port ([app/core/auth.py](app/core/auth.py))
with two adapters, chosen by `AUTH_PROVIDER`. Both check the RS256 signature
against the provider's published keys (fetched once and cached), the issuer and
the expiry, and both refuse ID tokens:

| `AUTH_PROVIDER` | Settings | Access token for this API means |
|---|---|---|
| `cognito` | `COGNITO_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_APP_CLIENT_ID` | `token_use=access` and `client_id` is the app client (Cognito access tokens have no `aud`) |
| `oidc` | `OIDC_ISSUER`, `OIDC_JWKS_URL`, `OIDC_AUDIENCE` (default `docq-api`) | `aud` contains `OIDC_AUDIENCE`; an ID token's `aud` is the UI's client, so it fails |

### Logging in: authorization code + PKCE

The Streamlit UI signs users in with the OAuth 2.0 authorization code flow and
PKCE ([frontend/oidc_login.py](frontend/oidc_login.py)). It is a public client
with no secret: it sends the S256 hash of a one-time verifier with the login
redirect and the verifier itself with the code, so an intercepted code cannot be
redeemed. The verifier is held server-side, keyed by `state`, single-use and
expiring after ten minutes, because the redirect back opens a new Streamlit
session. Access tokens are refreshed shortly before they expire. "Sign out" only
clears the UI's tokens; the provider's own session stays open.

Locally the provider is Keycloak, imported with a `docq` realm, a public
`docq-frontend` client that requires PKCE, a `docq-api` audience mapper and a
`demo` / `demo` user ([keycloak/docq-realm.json](keycloak/docq-realm.json), local
development only):

```bash
docker compose --profile auth up -d keycloak     # admin console: http://localhost:8080
```

```bash
# API (.env)
AUTH_ENABLED=true
AUTH_PROVIDER=oidc
OIDC_ISSUER=http://localhost:8080/realms/docq
OIDC_JWKS_URL=http://keycloak:8080/realms/docq/protocol/openid-connect/certs   # localhost:8080 outside compose

# Streamlit (.env.frontend)
AUTH_ENABLED=true
OIDC_AUTHORIZE_URL=http://localhost:8080/realms/docq/protocol/openid-connect/auth
OIDC_TOKEN_URL=http://keycloak:8080/realms/docq/protocol/openid-connect/token  # localhost:8080 outside compose
OIDC_CLIENT_ID=docq-frontend
OIDC_REDIRECT_URI=http://localhost:8501/
```

Keycloak issues tokens for the address the browser uses (`KC_HOSTNAME`), so the
issuer is `localhost:8080` even when the containers fetch keys and tokens from
`keycloak:8080`. Against Cognito the UI is unchanged: point the two URLs at the
user pool's managed login (`https://<domain>.auth.<region>.amazoncognito.com/oauth2/authorize`
and `/oauth2/token`) and use a public app client with the code grant. Social
sign-in (Google and others) is then federated by Cognito, which still issues
Cognito tokens, so neither the API nor the UI changes.

### Local HTTPS (optional)

The `caddy` service (`--profile tls`) puts HTTPS in front of Keycloak, the API and
Streamlit, with certificates from Caddy's own local CA ([caddy/Caddyfile](caddy/Caddyfile)).
The CA and its private key stay in the `caddy_data` volume; nothing is installed
in the operating system's trust store. Clients are given the CA's public root
certificate explicitly instead:

| HTTPS address | Proxies to (default) |
|---|---|
| `https://localhost:8443` | Keycloak (`KEYCLOAK_UPSTREAM`, `keycloak:8080`) |
| `https://localhost:8444` | API (`API_UPSTREAM`, `api:8000`) |
| `https://localhost:8445` | Streamlit (`STREAMLIT_UPSTREAM`, `streamlit:8501`) |

```bash
KEYCLOAK_PUBLIC_URL=https://localhost:8443 docker compose --profile auth --profile tls up -d keycloak caddy
docker compose --profile tls cp caddy:/data/caddy/pki/authorities/local/root.crt caddy/root.crt   # public root only; git-ignored
```

Then use `https://localhost:8443/realms/docq` in the issuer and login URLs,
`https://localhost:8445/` as the redirect URI, and point the clients at the root:
`OIDC_CA_FILE` for the API's key fetch and `LOCAL_CA_FILE` for the UI's calls to
Keycloak and the API. Both apply to those calls only. Don't use `SSL_CERT_FILE`
or `REQUESTS_CA_BUNDLE` for this: they replace a process's trusted roots, and the
API then fails its first call to a public host (the embedding model's download
check on startup). The local realm sends `Strict-Transport-Security: max-age=0`,
so plain-HTTP apps on `localhost` are not pushed to HTTPS. Browsers will warn
about the certificate, since its CA is not installed in the system store.

**What has been verified.** Unit tests sign tokens with a locally generated RSA
key. Against the local Keycloak, the real PKCE flow logs in, a reused code and a
wrong verifier are refused, a login without a code challenge is refused, and
docq's `OidcVerifier` accepts the access token and refuses the ID token with
keys fetched over the compose network. The running API returns `401` without a
token or with the ID token and `200` with the access token. In a browser, the
Streamlit login signs the demo user in and out, its calls to protected endpoints
succeed with the token, and a forged redirect is refused. Over local HTTPS
through Caddy, the same login, verifier and API checks pass, with the CA given
to each client explicitly; Streamlit is served through it, websocket included,
but the browser sign-in has not been run there. The Cognito adapter has not been run
against a live user pool. The MCP server's API client sends no token
yet, so it only works with auth off.

## MCP server

`mcp_server/` exposes the corpus to any MCP client — Claude Desktop, Claude Code,
or an agent framework — as four tools:

| Tool | |
|---|---|
| `list_documents` | ids, filenames and ingestion status, for scoping a query |
| `search_documents` | retrieved passages, no generation |
| `ask_documents` | DocQ's own answer, with citations |
| `describe_retrieval_config` | which retriever, reranker and model served the request |

The split between the middle two is the point. An MCP client is itself a model, so
having DocQ generate prose for it to summarise costs a second generation and throws
away the evidence. `search_documents` is the recommended tool and returns full chunk
text rather than the 300-character preview the answer path returns; `ask_documents`
exists for when DocQ's own prompt, model and guardrails should produce the answer.

Both go through the same input guard as the HTTP API, so an MCP client cannot use
the retrieval path to route around it.

The server talks to the API over HTTP rather than importing `app`. A client spawns
it on demand, and importing the application would pull torch, sentence-transformers,
chromadb and a database connection into a process whose job is to forward a
question.

```bash
uv sync --extra mcp
DOCQ_API_URL=http://localhost:8000 uv run python -m mcp_server.server
```

For Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "docq": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/docq", "python", "-m", "mcp_server.server"],
      "env": { "DOCQ_API_URL": "http://localhost:8000" }
    }
  }
}
```

`DOCQ_TIMEOUT` defaults to 120s because generation against a local model is slow;
`DOCQ_MCP_TRANSPORT` accepts `stdio` (default), `sse` or `streamable-http`.

## Evaluation

### Retrieval quality

Scored without an LLM in the loop, so it is fast and deterministic.

```bash
python -m evals.cli generate --per-doc 25 --model mistral:latest  # build a golden set
python -m evals.cli inspect                                        # summarize it
python -m evals.cli run --configs hybrid-pool-only,hybrid-minilm,hybrid-bge
```

Reports recall@k, precision@k, nDCG@k, MRR and hit-rate, with a paired per-query
comparison between configurations:

| config | recall@5 | nDCG@5 | MRR | latency |
|---|---|---|---|---|
| hybrid-pool-only | 0.897 | 0.799 | 0.766 | 40 ms |
| hybrid-minilm | 0.882 | 0.859 | 0.853 | 96 ms |
| hybrid-bge | 0.882 | 0.841 | 0.829 | 516 ms |

*(68-question golden set.)* The paired comparison is where the answer is:

| metric | config | delta vs baseline | wins/losses | 95% interval |
|---|---|---|---|---|
| nDCG@5 | hybrid-minilm | +0.060 | 13 / 3 | [+0.011, +0.111] |
| MRR | hybrid-minilm | +0.086 | 13 / 3 | [+0.025, +0.150] |
| nDCG@5 | hybrid-bge | +0.043 | 12 / 6 | [-0.011, +0.094] *(inconclusive)* |
| MRR | hybrid-bge | +0.063 | 12 / 6 | [-0.006, +0.127] *(inconclusive)* |

**The MiniLM cross-encoder earns its 56ms**: its nDCG and MRR intervals both
exclude zero, on 68 queries. BGE adds 476ms — eight and a half times as much —
and its interval still spans zero, so on this corpus it cannot be shown to help
at all. Neither
reranker moves recall@5, which is the expected shape: reranking reorders the
candidate pool, it does not go and find anything new.

On the 13-question set every one of these differences was inconclusive. The
harness was right to say so, and the fix was more questions, not a better story
about the same ones.

Three decisions that make these numbers mean something:

- **The baseline is `hybrid-pool-only`, not `hybrid-baseline`.** Hybrid normalizes
  fusion scores over the candidates it actually fetched, so retrieving 20 and
  truncating to 5 is not the same ranking as retrieving 5. Comparing a reranker
  against the production path would credit it with that difference.
- **Every reranker sees an identical candidate pool.** Results are cached and handed
  out as copies, since rerankers mutate scores and sort in place.
- **Differences are reported as paired wins/losses with a bootstrap interval**, and
  marked inconclusive when the interval spans zero. Below ~30 questions almost
  everything is.

### Tracking runs

Every comparison can be logged to MLflow, so a change in retrieval is a diff
between two runs rather than a number someone remembers.

```bash
uv sync --extra tracking
python -m evals.cli run --configs hybrid-pool-only,hybrid-bge --track
uvx mlflow ui --backend-store-uri sqlite:///mlflow.db
```

One parent run per comparison holds the markdown report; one nested run per
configuration holds its params, metrics and per-query outcomes. Three details
that matter more than the wiring:

- **The interval is logged next to the delta.** A tracking UI sorted on mean
  delta will happily rank noise first, so `delta_recall_at_5_conclusive` is 0
  whenever the 95% interval spans zero — the same caveat the report prints.
- **`recall@5` is logged as `recall_at_5`.** MLflow rejects `@` in metric
  names, which would otherwise fail the whole log call rather than one metric.
- **Tracking cannot break an evaluation.** It runs after the reports are on
  disk, and an unreachable backend is warned about, not raised.

The local default is `sqlite:///mlflow.db`, because MLflow 3 put the `./mlruns`
file store into maintenance mode and now refuses it. Set `MLFLOW_TRACKING_URI`
or pass `--tracking-uri` to log to a server instead.

### Golden set generation

Questions are generated from the ingested corpus and gated on quality, because a
weak test set silently invalidates every comparison. Questions that lift 3-word
phrases from their source chunk are regenerated, then dropped: keyword search finds
those trivially, which flatters BM25 and leaves a reranker nothing to fix. Gating on
phrases rather than words avoids penalising a question for naming its subject.

Chunk ids are recorded alongside each question — without them there is no ground
truth to score retrieval against.

A question that points back at its source is dropped too: "what does the given
passage say about X" cannot test retrieval, because answering it requires
already knowing which passage was meant. That screen is two-tiered, and the
second tier exists because the first was wrong. "The passage" is always a
pointer. "The context" usually is not — *"what is a Skill in the context of
Claude"* names its subject perfectly well — and only becomes one when a deictic
qualifier attaches it to the source, as in *"the given context"*. Treating both
groups alike either threw away good questions or kept unanswerable ones,
depending on which way the list was drawn.

**The current set is 68 questions, reviewed by hand on top of those automatic
gates.** The gates cannot catch everything a 7B generator produces: a third of
the drops were questions too generic for any single chunk to own, and another
third were mangled proper nouns — "Cloud Code", "Clang", "Cloud Make" — where
the model misheard the product it was reading about. `generator.review` in the
dataset records the count and the reasons.

Set size is not a detail here. See the cutoff calibration above for what
13 questions got wrong that 68 got right, and why the error ran in the unsafe
direction rather than merely being noisy.

### Answer quality

Run after retrieval has been checked, so a low faithfulness score can be attributed
correctly: missing context is a retrieval problem wearing a generation problem's
clothes.

```bash
python scripts/evaluate.py --limit 10      # Ragas over the golden set
python scripts/score_traces.py --limit 20  # score real traces from Langfuse
```

Both judges run against local Ollama rather than a hosted API.

### Against the reference answer

The same run also scores each answer against the reference answer in the golden
set — a third category beside retrieval ranking and LLM-as-judge, and the only
one with no model deciding the verdict:

| | |
|---|---|
| ROUGE-1 / ROUGE-2 | clipped n-gram overlap; repeating a word cannot score twice |
| ROUGE-L | longest common subsequence, so a reordered clause is penalised less than a changed fact |
| BERTScore | greedy cosine matching between contextual token embeddings |

Both are implemented in `evals/text_metrics.py` rather than imported. ROUGE is
n-gram and LCS counting; BERTScore runs against the MiniLM encoder the project
already loads, which keeps evaluation on the machine and avoids pulling a
second encoder whose only job would be scoring.

Two things to know before reading the numbers:

- **BERTScore's absolute value is not comparable to published figures.** Those
  use roberta-large rescaled against a baseline of random pairs; this uses
  MiniLM with no rescaling, and the range an encoder produces is a property of
  that encoder. It is a between-run comparison, not a grade.
- **Questions with no reference answer are skipped, not scored zero**, and the
  report says how many of them there were. This is the same NaN convention the
  retrieval metrics use.

ROUGE-2 is the cheap check and BERTScore is the one that earns its cost: a
correct answer worded differently from the reference shares almost no bigrams
with it, and only the embedding-based score notices it was right anyway.

## Development

```bash
uv sync
uv run ruff check .
uv run pytest
```

Running scripts from the host rather than inside a container needs a `DB_URL`
pointing at `localhost`.

## Layout

| Path | |
|---|---|
| `app/api/` | FastAPI routes |
| `app/services/retrieval/` | Retrievers, reranking, query transforms |
| `app/services/qa/` | Prompt management and the QA service |
| `app/services/guardrails/` | Input and output guards |
| `mcp_server/` | MCP server over the corpus |
| `evals/` | Retrieval metrics, golden set, A/B harness |
| `scripts/` | Answer-quality evaluation and trace scoring |
| `bedrock_shim/`, `colbert_reranker/` | Sidecar services |
| `frontend/` | Streamlit UI |
