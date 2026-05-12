from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_url: str = "postgresql+asyncpg://docq:docqpass@db:5432/docq"
    redis_url: str = "redis://redis:6379/0"
    log_level: str = "INFO"
    app_name: str = "DocQ"
    debug: bool = False
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"


settings = Settings()
