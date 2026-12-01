"""Runtime settings, read from the environment (and a local `.env` file if present)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_TOKEN_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8000, ge=1, le=65535)
    mcp_path: str = "/mcp"
    mcp_auth_token: SecretStr | None = Field(
        default=None,
        description=f"Bearer token required in HTTP mode, at least {MIN_TOKEN_LENGTH} characters.",
    )
    mcp_allowed_hosts: list[str] = Field(
        default_factory=list,
        description="Extra Host header values accepted in HTTP mode (DNS rebinding protection).",
    )
    max_xml_bytes: int = Field(default=1_000_000, ge=1_000, le=10_000_000)
    rate_table_path: Path | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    def http_token(self) -> str:
        """The bearer token, or an error explaining why HTTP mode cannot start."""
        token = self.mcp_auth_token.get_secret_value() if self.mcp_auth_token else ""
        if len(token) < MIN_TOKEN_LENGTH:
            raise ValueError(
                f"HTTP transport requires MCP_AUTH_TOKEN with at least {MIN_TOKEN_LENGTH} "
                'characters, e.g. python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        return token
