"""Static bearer-token authentication for the streamable HTTP transport.

The SDK's built-in auth (`AuthSettings` + `TokenVerifier`) is designed for an OAuth 2.1
resource server: it publishes protected-resource metadata pointing at an authorization
server. A single shared token has no issuer, so advertising one would be misleading.
This is a plain ASGI middleware instead - not `BaseHTTPMiddleware`, which buffers and would
break the SSE streams the transport uses. Moving to OAuth means passing a `TokenVerifier`
and `AuthSettings` to `FastMCP` and removing this wrapper.
"""

from __future__ import annotations

import hmac
import json
import logging

from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)


class BearerTokenMiddleware:
    def __init__(self, app: ASGIApp, token: str, protected_prefix: str = "/mcp") -> None:
        if not token:
            raise ValueError("token must not be empty")
        self.app = app
        self._expected = f"Bearer {token}".encode()
        self.protected_prefix = protected_prefix.rstrip("/")

    def _authorized(self, scope: Scope) -> bool:
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                return hmac.compare_digest(value, self._expected)
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path: str = scope.get("path", "")
        protected = path == self.protected_prefix or path.startswith(self.protected_prefix + "/")
        if scope["type"] != "http" or not protected or self._authorized(scope):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        logger.warning(
            "rejected unauthenticated request",
            extra={"event": "auth_rejected", "path": path, "client": client[0] if client else None},
        )
        body = json.dumps(
            {"error": "unauthorized", "error_description": "Missing or invalid bearer token."}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"www-authenticate", b'Bearer realm="br-tax-mcp"'),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
