# AGENTS.md

Tool-agnostic harness contract for any autonomous coding agent working in this repository
(Claude Code, Codex, Cursor, etc.). See [CLAUDE.md](CLAUDE.md) for project context,
architecture, and codebase conventions — keep both files in sync when either changes.

## Bootstrap

- Python deps: `uv sync` (project uses `uv` — see [pyproject.toml](pyproject.toml),
  `requires-python = ">=3.13"`).
- Infra only (for running the API/worker outside Docker): `docker compose up -d db redis ollama`.
- Full stack: `docker compose up`.
- Frontend deps are separate: [frontend/requirements.txt](frontend/requirements.txt), installed
  inside the `streamlit` container build.

## Verification checklist before declaring work done

Run what's relevant to the change; for anything touching `app/` run all of these:

1. `ruff check .` — lint must be clean.
2. `pytest` — must pass (baseline coverage is thin, so passing tests is a floor, not proof of
   correctness — say so explicitly if you couldn't exercise the actual behavior).
3. `docker compose config` — sanity-check compose file changes parse before assuming they work.
4. For API changes: bring up `api` and hit `GET /health` (or the specific changed endpoint)
   rather than relying on lint/tests alone.

## Safety rules

- Never run `docker compose down -v` (destroys `pgdata`/`clickhouse_data`/`minio_data` volumes)
  without explicit user confirmation.
- Never manually `DROP`/`TRUNCATE` tables (especially `document_chunks`, `documents`) — use
  Alembic migrations for schema changes.
- Only *add* new files under [alembic/versions/](alembic/versions/); don't edit existing applied
  migrations retroactively.
- Treat every `.env*` file as secret material: never print, log, or commit its contents, and
  never paste values from it into commit messages or PR descriptions.
- Don't add a new top-level dependency to `pyproject.toml` or `frontend/requirements.txt`
  without flagging it to the user first — several libraries named on the project's public
  portfolio page (ChromaDB, DeepEval, NeMo Guardrails, FastMCP, boto3/Bedrock, pydantic-ai)
  are *not* currently dependencies; don't assume they should be added opportunistically.

## Scope discipline

- This is a portfolio/learning project, not a large team codebase — prefer small, verifiable
  diffs over speculative abstractions or "while I'm here" refactors.
- If you find dead code or duplication (e.g. `service_old.py`,
  `prompt_service.py`/`qa_service.py` overlap noted in CLAUDE.md), flag it rather than deleting
  or merging it unprompted.
- When a requested feature maps to a gap between the portfolio page's described architecture
  and the actual code, say so explicitly rather than quietly implementing a partial version.
