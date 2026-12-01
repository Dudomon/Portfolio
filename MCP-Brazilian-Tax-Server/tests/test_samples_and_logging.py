from __future__ import annotations

import json
import logging
import subprocess
import sys

import pytest

from br_tax_mcp.logging_setup import JsonFormatter
from br_tax_mcp.server import tool_call

from conftest import PROJECT_ROOT


def test_bundled_samples_are_up_to_date() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/generate_samples.py", "--check"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord(
        "br_tax_mcp.tools", logging.INFO, __file__, 1, "tool call", None, None
    )
    record.tool = "validate_cnpj"
    record.duration_ms = 1.5
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "tool call"
    assert payload["tool"] == "validate_cnpj"
    assert payload["duration_ms"] == 1.5
    assert payload["level"] == "INFO"


def test_internal_errors_are_not_leaked(caplog: pytest.LogCaptureFixture) -> None:
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: PLC0415

    caplog.set_level(logging.INFO)
    with pytest.raises(ToolError) as excinfo, tool_call("demo"):
        raise KeyError("secret internal detail")
    assert "secret internal detail" not in str(excinfo.value)
    assert "reference" in str(excinfo.value)
    outcomes = [getattr(r, "outcome", None) for r in caplog.records]
    assert "internal_error" in outcomes
