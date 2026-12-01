"""Shared fixtures: settings, the rate table, the server and the synthetic samples."""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP
from pydantic import SecretStr

from br_tax_mcp.config import Settings
from br_tax_mcp.domain.rates import RateTable, bundled_rate_table
from br_tax_mcp.server import build_server, sample_xml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_TOKEN = "test-token-0123456789-abcdefghijklmnop"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        mcp_auth_token=SecretStr(TEST_TOKEN),
        max_xml_bytes=200_000,
    )


@pytest.fixture
def table() -> RateTable:
    return bundled_rate_table()


@pytest.fixture
def valid_xml() -> str:
    return sample_xml("valid")


@pytest.fixture
def inconsistent_xml() -> str:
    return sample_xml("inconsistent")


@pytest.fixture
def server(settings: Settings) -> FastMCP:
    return build_server(settings)
