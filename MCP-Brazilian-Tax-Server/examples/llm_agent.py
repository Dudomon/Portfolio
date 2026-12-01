"""Wire the MCP server to Claude: an LLM decides which fiscal tools to call.

REQUIRES YOUR OWN ANTHROPIC CREDENTIALS (ANTHROPIC_API_KEY or an `ant auth login` profile)
and spends tokens on your account. Not run as part of this project's verification.

    uv sync --group llm-example
    uv run python examples/llm_agent.py "Audit the sample NF-e and tell me if it can be booked."

The loop is the plain Messages API tool-use loop: MCP tools are listed once and passed to
Claude as tool definitions (name, description, input schema); each `tool_use` block is
executed through the MCP session and returned as a `tool_result`.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any

import anthropic
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.types import TextContent, TextResourceContents
from pydantic import AnyUrl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-opus-5-5"
MAX_TURNS = 12
SYSTEM = (
    "You are a Brazilian tax analyst assistant. Use the provided tools for every check and "
    "calculation; never compute taxes yourself. Rates come from an illustrative sample table: "
    "say so whenever you report a calculated amount."
)


async def run(question: str) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "br_tax_mcp", "--transport", "stdio"],
        env={**get_default_environment(), "LOG_LEVEL": "WARNING"},
        cwd=PROJECT_ROOT,
    )
    client = anthropic.AsyncAnthropic()
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
            for t in (await session.list_tools()).tools
        ]
        sample = await session.read_resource(AnyUrl("brtax://samples/nfe/inconsistent"))
        sample_text = sample.contents[0]
        assert isinstance(sample_text, TextResourceContents)

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"{question}\n\n<nfe_xml>\n{sample_text.text}\n</nfe_xml>",
            }
        ]
        for _ in range(MAX_TURNS):
            response = await client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                tools=tools,
                messages=messages,
                output_config={"effort": "medium"},
                # Server-side refusal fallback: a declined request is retried on a fallback model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "refusal":
                print("The model declined this request.")
                return
            # Append the full content (thinking and tool_use blocks must be passed back as-is).
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                for block in response.content:
                    if block.type == "text":
                        print(block.text)
                return

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"-> {block.name}({', '.join(block.input)})", file=sys.stderr)
                result = await session.call_tool(block.name, block.input)
                if result.structuredContent is not None:
                    content = json.dumps(result.structuredContent, ensure_ascii=False)
                else:
                    content = "\n".join(
                        c.text for c in result.content if isinstance(c, TextContent)
                    )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                        "is_error": result.isError,
                    }
                )
            # All results of one turn go back in a single user message.
            messages.append({"role": "user", "content": results})
        print(f"Stopped after {MAX_TURNS} turns.")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(run(" ".join(sys.argv[1:]) or "Audit this NF-e. Can it be booked?"))
