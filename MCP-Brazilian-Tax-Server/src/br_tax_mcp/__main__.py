"""Command-line entry point: `br-tax-mcp [--transport stdio|http]`."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn
from starlette.types import ASGIApp

from br_tax_mcp.auth import BearerTokenMiddleware
from br_tax_mcp.config import Settings
from br_tax_mcp.logging_setup import configure_logging
from br_tax_mcp.server import build_server

logger = logging.getLogger("br_tax_mcp")


def create_http_app(settings: Settings) -> ASGIApp:
    """Streamable HTTP app with bearer-token protection on the MCP endpoint."""
    token = settings.http_token()
    app = build_server(settings).streamable_http_app()
    return BearerTokenMiddleware(app, token=token, protected_prefix=settings.mcp_path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="br-tax-mcp", description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "http"], help="overrides MCP_TRANSPORT")
    parser.add_argument("--host", help="overrides MCP_HOST (http only)")
    parser.add_argument("--port", type=int, help="overrides MCP_PORT (http only)")
    args = parser.parse_args(argv)

    overrides = {
        key: value
        for key, value in {
            "mcp_transport": args.transport,
            "mcp_host": args.host,
            "mcp_port": args.port,
        }.items()
        if value is not None
    }
    settings = Settings(**overrides)
    configure_logging(settings.log_level)

    if settings.mcp_transport == "stdio":
        logger.info("starting", extra={"event": "startup", "transport": "stdio"})
        build_server(settings).run(transport="stdio")
        return

    try:
        app = create_http_app(settings)
    except ValueError as exc:
        logger.error(str(exc), extra={"event": "startup_failed"})  # noqa: TRY400
        sys.exit(2)
    logger.info(
        "starting",
        extra={
            "event": "startup",
            "transport": "http",
            "host": settings.mcp_host,
            "port": settings.mcp_port,
            "path": settings.mcp_path,
        },
    )
    uvicorn.run(app, host=settings.mcp_host, port=settings.mcp_port, log_config=None)


if __name__ == "__main__":
    main()
