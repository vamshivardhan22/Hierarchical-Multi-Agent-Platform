"""Application configuration powered by Pydantic Settings."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Stratagem Hierarchical Multi-Agent Platform"
    app_env: str = "development"
    log_level: str = "INFO"

    # Redis memory & messaging
    redis_url: str = "redis://localhost:6379/0"
    redis_fallback_to_memory: bool = True
    session_ttl_seconds: int = 86400
    max_memory_turns: int = 12

    # LLM routing
    default_provider: str = "auto"  # auto | openai | anthropic | gemini | local
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5-20251001"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = 35.0
    max_output_tokens: int = 1800

    # Orchestration, evaluation & self-debugging
    max_debug_retries: int = 3
    eval_pass_threshold: float = 0.75
    sandbox_timeout_seconds: float = 5.0
    circuit_breaker_threshold: int = 3
    circuit_breaker_reset_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
