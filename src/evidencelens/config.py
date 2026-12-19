"""Typed application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Locked LiteLLM model IDs for each role.
ADVOCATE_MODEL_ID = "nvidia_nim/nvidia/nemotron-3.5-lightning-30b-a3b"
SKEPTIC_MODEL_ID = "nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b"
FRAMER_MODEL_ID = "openrouter/deepseek/deepseek-v4.1-flash-1214"
JUDGE_MODEL_ID = "openrouter/deepseek/deepseek-v4.1-flash-1214"


class Settings(BaseSettings):
    """Runtime settings. Secrets come only from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    nvidia_nim_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    nvidia_nim_api_base: str | None = None
    openrouter_api_base: str | None = None

    advocate_model: str = ADVOCATE_MODEL_ID
    skeptic_model: str = SKEPTIC_MODEL_ID
    framer_model: str = FRAMER_MODEL_ID
    judge_model: str = JUDGE_MODEL_ID

    nim_rpm_limit: int = Field(default=32, ge=1)
    max_agent_steps: int = Field(default=3, ge=1)
    max_retries: int = Field(default=3, ge=0)
    db_path: str = "evidencelens.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
