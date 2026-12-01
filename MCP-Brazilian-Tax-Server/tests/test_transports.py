"""The two real transports: a stdio subprocess and streamable HTTP behind bearer auth."""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.client.streamable_http import streamable_http_client

from br_tax_mcp.__main__ import create_http_app
from br_tax_mcp.config import Settings

from conftest import PROJECT_ROOT, TEST_TOKEN


async def test_stdio_subprocess() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "br_tax_mcp", "--transport", "stdio"],
        env={**get_default_environment(), "LOG_LEVEL": "WARNING"},
        cwd=PROJECT_ROOT,
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        assert init.serverInfo.name == "br-tax-mcp"
        assert init.serverInfo.version == "0.1.0"
        tools = await session.list_tools()
        assert len(tools.tools) == 7
        result = await session.call_tool("validate_cnpj", {"cnpj": "11.222.333/0001-81"})
        assert result.structuredContent is not None
        assert result.structuredContent["valid"] is True


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def http_url() -> Iterator[str]:
    from pydantic import SecretStr  # noqa: PLC0415

    port = _free_port()
    settings = Settings(_env_file=None, mcp_port=port, mcp_auth_token=SecretStr(TEST_TOKEN))
    config = uvicorn.Config(
        create_http_app(settings), host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_http_requires_token(http_url: str) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    headers = {"accept": "application/json, text/event-stream"}
    missing = httpx.post(f"{http_url}/mcp", json=body, headers=headers)
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"].startswith("Bearer")
    wrong = httpx.post(
        f"{http_url}/mcp", json=body, headers={**headers, "authorization": "Bearer nope"}
    )
    assert wrong.status_code == 401


def test_http_health_is_public(http_url: str) -> None:
    response = httpx.get(f"{http_url}/healthz")
    assert response.status_code == 200
    assert response.json()["rate_table"] == "2026.1-sample"


async def test_http_session_with_token(http_url: str) -> None:
    client = httpx.AsyncClient(headers={"authorization": f"Bearer {TEST_TOKEN}"}, timeout=30)
    async with (
        client,
        streamable_http_client(f"{http_url}/mcp", http_client=client) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        assert len((await session.list_tools()).tools) == 7
        result = await session.call_tool(
            "parse_nfe_access_key",
            {"access_key": "35261198765432000198550010000045211739201843"},
        )
        assert result.structuredContent is not None
        assert result.structuredContent["number"] == 4521


def test_http_refuses_to_start_without_strong_token() -> None:
    with pytest.raises(ValueError, match="MCP_AUTH_TOKEN"):
        create_http_app(Settings(_env_file=None))
