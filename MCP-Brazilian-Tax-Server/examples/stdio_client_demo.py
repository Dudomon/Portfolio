"""Scripted MCP client: start the server over stdio and walk through an NF-e audit.

No LLM and no API key: this is the exact sequence of protocol calls an agent would make,
run against the bundled synthetic NF-e samples.

    uv run python examples/stdio_client_demo.py
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.types import TextContent, TextResourceContents
from pydantic import AnyUrl

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def heading(title: str) -> None:
    print(f"\n=== {title} ===")


async def call(session: ClientSession, tool: str, **arguments: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, arguments)
    if result.isError:
        first = result.content[0]
        message = first.text if isinstance(first, TextContent) else str(first)
        raise RuntimeError(f"{tool} failed: {message}")
    assert result.structuredContent is not None
    return result.structuredContent


async def read_text(session: ClientSession, uri: str) -> str:
    contents = (await session.read_resource(AnyUrl(uri))).contents[0]
    assert isinstance(contents, TextResourceContents)
    return contents.text


async def run() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "br_tax_mcp", "--transport", "stdio"],
        env={**get_default_environment(), "LOG_LEVEL": "WARNING"},
        cwd=PROJECT_ROOT,
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        heading(f"Connected to {init.serverInfo.name} {init.serverInfo.version}")

        tools = (await session.list_tools()).tools
        print(f"{len(tools)} tools:")
        for tool in tools:
            print(f"  - {tool.name}: {(tool.description or '').splitlines()[0]}")
        resources = (await session.list_resources()).resources
        templates = (await session.list_resource_templates()).resourceTemplates
        prompts = (await session.list_prompts()).prompts
        print("resources:", ", ".join(str(r.uri) for r in resources))
        print("resource templates:", ", ".join(t.uriTemplate for t in templates))
        print("prompts:", ", ".join(p.name for p in prompts))

        rates = json.loads(await read_text(session, "brtax://rates/current"))
        print(f"rate table {rates['version']}: {rates['status']}")

        heading("1. Load the synthetic NF-e (resource brtax://samples/nfe/valid)")
        xml = await read_text(session, "brtax://samples/nfe/valid")
        doc = await call(session, "parse_nfe_xml", xml=xml)
        print(f"NF-e {doc['series']}-{doc['number']} issued {doc['issued_at']}")
        print(f"  from {doc['emitter']['name']} ({doc['emitter']['uf']})")
        print(f"  to   {doc['recipient']['name']} ({doc['recipient']['uf']})")
        for item in doc["items"]:
            print(
                f"  item {item['number']}: {item['description']} - {item['gross_value']} "
                f"(ICMS {item['icms']['amount']}, IPI {item['ipi']['amount']})"
            )
        print(f"  invoice total (vNF): {doc['totals']['invoice_total']}")

        heading("2. Access key and parties")
        key = await call(session, "parse_nfe_access_key", access_key=doc["access_key"])
        print(
            f"key valid={key['valid']} uf={key['uf']} {key['year_month']} model={key['model']} "
            f"number={key['number']} check digit={key['check_digit']}"
        )
        for role in ("emitter", "recipient"):
            check = await call(session, "validate_cnpj", cnpj=doc[role]["document"])
            print(f"{role} CNPJ {check['formatted']} valid={check['valid']}")
        alnum = await call(session, "validate_cnpj", cnpj="12.ABC.345/01DE-35")
        print(f"alphanumeric CNPJ 12.ABC.345/01DE-35 valid={alnum['valid']}")

        heading("3. Consistency check: valid sample, then the sample with planted errors")
        report = await call(session, "check_nfe_consistency", xml=xml)
        print(f"valid sample: consistent={report['consistent']} findings={len(report['findings'])}")
        bad_xml = await read_text(session, "brtax://samples/nfe/inconsistent")
        report = await call(session, "check_nfe_consistency", xml=bad_xml)
        print(
            f"inconsistent sample: consistent={report['consistent']} errors={report['error_count']}"
        )
        for finding in report["findings"]:
            print(f"  [{finding['code']}] {finding['location']}: {finding['message']}")

        heading("4. Recalculate item 1 taxes from the rate table")
        first = doc["items"][0]
        taxes = await call(
            session,
            "calculate_taxes",
            product_value=first["gross_value"],
            origin_uf=doc["emitter"]["uf"],
            destination_uf=doc["recipient"]["uf"],
            ncm=first["ncm"],
        )
        for line in taxes["taxes"]:
            print(
                f"  {line['tax']:<7} base {line['base']:>9} x {line['rate']:>5}% = "
                f"{line['amount']:>8}  ({line['rate_source']})"
            )
        print(f"  assumptions: {'; '.join(taxes['assumptions'][:2])} ...")

        heading("5. CBS/IBS transition for the same operation")
        sim = await call(
            session,
            "simulate_tax_reform",
            value=doc["totals"]["products"],
            origin_uf=doc["emitter"]["uf"],
            destination_uf=doc["recipient"]["uf"],
            ncm=first["ncm"],
        )
        print(f"  today: {sim['current_burden']} ({sim['current_effective_rate']}%)")
        for year in sim["years"]:
            flag = " (test phase, offset)" if year["test_phase"] else ""
            print(
                f"  {year['year']}: burden {year['total_burden']:>9} "
                f"({year['effective_rate']:>5}%) change {year['change_vs_current']:>8}{flag}"
            )
        print(f"  NOTE: {sim['disclaimer'][:110]}...")

        heading("6. Error handling: a malicious XML (XXE) is refused")
        result = await session.call_tool(
            "parse_nfe_xml",
            {"xml": '<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><NFe>&e;</NFe>'},
        )
        message = result.content[0]
        print(
            f"isError={result.isError}: {message.text if isinstance(message, TextContent) else ''}"
        )

        heading("7. Prompt template")
        prompt = await session.get_prompt(
            "reform_impact_briefing", {"value": "10000", "origin_uf": "SP", "destination_uf": "BA"}
        )
        text = prompt.messages[0].content
        print(text.text[:200] + "..." if isinstance(text, TextContent) else text)


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy code page
    asyncio.run(run())
