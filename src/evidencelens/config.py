"""Typed application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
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
    exa_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    nvidia_nim_api_base: str | None = None
    openrouter_api_base: str | None = None
    search_provider: Literal["auto", "exa", "tavily"] = "auto"

    # Accept both ADVOCATE_MODEL and ADVOCATE_MODEL_ID from the environment/.env.
    advocate_model: str = Field(
        default=ADVOCATE_MODEL_ID,
        validation_alias=AliasChoices("advocate_model", "advocate_model_id"),
    )
    skeptic_model: str = SKEPTIC_MODEL_ID
    framer_model: str = FRAMER_MODEL_ID
    judge_model: str = JUDGE_MODEL_ID

    nim_rpm_limit: int = Field(default=32, ge=1)
    max_agent_steps: int = Field(default=3, ge=1)
    max_retries: int = Field(default=3, ge=0)
    request_timeout_seconds: float = Field(default=90.0, gt=0)
    fetch_timeout_seconds: float = Field(default=15.0, gt=0)
    fetch_max_chars: int = Field(default=12000, ge=1)
    fetch_max_bytes: int = Field(default=2_000_000, ge=1)
    db_path: str = "evidencelens.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
