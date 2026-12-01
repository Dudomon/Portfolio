"""Pure-Python fiscal domain layer.

Nothing in this package imports the MCP SDK: every function is deterministic, takes plain
values and returns Pydantic models, so it can be tested and reused without a server.
"""

from br_tax_mcp.domain.errors import FiscalInputError

__all__ = ["FiscalInputError"]
