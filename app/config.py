from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    app_name: str = "DocQ"
    debug: bool = False
    ## external services
    db_url: str = "postgresql+asyncpg://docq:docqpass@db:5432/docq"
    myredis_url: str = "redis://:mystrongpassword@redis:6379/0"
    ## llm
    llm_provider: str = "ollama"  # "ollama", "openai" or "bedrock"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    ## bedrock
    bedrock_model_id: str = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    bedrock_region: str = "us-east-1"
    # set to the local shim (e.g. http://bedrock-shim:8100) for development
    bedrock_endpoint_url: str | None = None
    bedrock_access_key: str = ""
    bedrock_secret_key: str = ""
    bedrock_read_timeout: int = 120
    ## cost reporting
    # Per million tokens, the unit every vendor quotes. Left at 0 so a hosted
    # model with no rate configured reports cost as unknown rather than as
    # zero; a self-hosted model is 0.0 regardless, having no per-token price.
    llm_input_price_per_mtok: float = 0.0
    llm_output_price_per_mtok: float = 0.0
    ## telemetry
    langfuse_enabled: bool = True
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://langfuse-web:3000"
    # Comma-separated labels; each question is scored with the nearest by embedding.
    trace_topics: str = ""
    trace_topic_min_similarity: float = 0.3
    retriever: str = "hybrid"
    reranker_model: str | None = None
    reranker_candidate_multiplier: int = 2
    ## colbert reranking sidecar (isolated: its library pins an older
    ## sentence-transformers than this application requires)
    colbert_url: str = "http://colbert-reranker:8200"
    colbert_timeout: int = 60
    ## chroma
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    chroma_timeout: int = 30
    chroma_enabled: bool = False
    ## evaluation judges (these exist in .env but were previously undeclared,
    ## so pydantic-settings dropped them and the evaluators used hardcoded values)
    eval_ollama_model: str = ""
    eval_ollama_host: str = ""
    ## confidence cutoff
    # Read against ChunkResult.relevance, which is absolute: the cross-encoder's
    # calibrated probability when a reranker is configured, otherwise the raw
    # cosine. The two bars are deliberately defaulted differently.
    #
    # The relative floor is scale-free — it drops chunks worth less than a
    # fraction of the best one — so it is safe on either signal and is on by
    # default. It cannot empty the result set.
    confidence_relative_floor: float = 0.1
    # The absolute floor is the one that makes the system abstain, and the right
    # value depends on the corpus and on whether a reranker is running:
    # `python -m evals.cli cutoff` sweeps it against the labelled set and prints
    # the recall given up at each setting. It stays 0.0 here even though that
    # sweep has been run — the answer it gave (see the README) was fitted to four
    # documents and 13 queries, which makes it a setting for one deployment
    # rather than a default to ship to every other one.
    confidence_min_relevance: float = 0.0
    # 0 = no cap beyond top_k.
    confidence_max_chunks: int = 0
    ## semantic cache
    # Off by default: it changes which answer a question gets, so it should be
    # a decision rather than a surprise.
    semantic_cache_enabled: bool = False
    # Cosine on all-MiniLM-L6-v2. 0.95 is near-paraphrase; lowering it towards
    # 0.85 starts matching same-topic questions with different answers.
    semantic_cache_threshold: float = 0.95
    semantic_cache_ttl_seconds: int = 3600
    semantic_cache_max_entries: int = 200
    # Empty means MYREDIS_URL on db 1.
    semantic_cache_url: str = ""
    # Model and dimension are appended.
    semantic_cache_index_name: str = "semantic_cache_idx"
    ## authentication
    # Off by default so local mode and the MCP client work without a token.
    auth_enabled: bool = False
    auth_provider: str = "cognito"  # "cognito" or "oidc" (e.g. a local Keycloak)
    cognito_region: str = "eu-central-1"
    cognito_user_pool_id: str = ""
    cognito_app_client_id: str = ""
    # Separate from the issuer: under compose the API fetches keys from keycloak:8080.
    oidc_issuer: str = ""
    oidc_jwks_url: str = ""
    oidc_audience: str = "docq-api"
    # CA for the key fetch only (local HTTPS); empty uses the system roots.
    oidc_ca_file: str = ""
    ## guardrails
    guardrails_enabled: bool = True
    max_query_chars: int = 2000

    ## prompt
    prompt_source: str = "file"
    prompts_dir: str = str(Path(__file__).parent / "prompts")
    prompt_label: str = "qa-default"
    prompt_cache_ttl: int = 60


settings = Settings()
