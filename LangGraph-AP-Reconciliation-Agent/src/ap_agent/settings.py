"""Runtime settings, read from the environment (and `.env` when present)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage. Business data and LangGraph checkpoints live in separate SQLite files so the
    # checkpoint store can be swapped (e.g. for Postgres) without touching the ERP data.
    data_dir: Path = Field(default=Path("var"), alias="AP_DATA_DIR")
    policy_path: Path = Field(default=Path("config/reconciliation.toml"), alias="AP_POLICY_PATH")
    seed_path: Path = Field(default=Path("data/seed.json"), alias="AP_SEED_PATH")

    # LLM provider: "fake" is deterministic and offline; "openai" is any OpenAI-compatible
    # chat completions endpoint that supports JSON-schema structured output.
    llm_provider: Literal["fake", "openai"] = Field(default="fake", alias="LLM_PROVIDER")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_api_key: SecretStr | None = Field(default=None, alias="LLM_API_KEY")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")

    # Langfuse: tracing is enabled only when both keys are set.
    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: str | None = Field(default=None, alias="LANGFUSE_BASE_URL")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: Literal["json", "text"] = Field(default="json", alias="LOG_FORMAT")

    @property
    def business_db_path(self) -> Path:
        return self.data_dir / "ap.sqlite"

    @property
    def checkpoint_db_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)
