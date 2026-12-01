"""Tools, resources and prompts exercised through a real MCP client session.

The session speaks JSON-RPC to the server over in-memory streams, so schemas, structured
output validation and error mapping all go through the SDK exactly as they would over stdio.
Each test opens its own session inside the test task: anyio cancel scopes must be entered
and exited in the same task, which an async-generator fixture would not guarantee.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session as connect
from mcp.types import CallToolResult, TextContent, TextResourceContents
from pydantic import AnyUrl

EXPECTED_TOOLS = {
    "validate_cnpj",
    "validate_cpf",
    "parse_nfe_access_key",
    "parse_nfe_xml",
    "check_nfe_consistency",
    "calculate_taxes",
    "simulate_tax_reform",
}
SAMPLE_KEY = "35261198765432000198550010000045211739201843"


def structured(result: CallToolResult) -> dict[str, Any]:
    assert not result.isError, result.content
    assert result.structuredContent is not None
    return result.structuredContent


def error_text(result: CallToolResult) -> str:
    assert result.isError
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


async def test_lists_tools_with_schemas_and_annotations(server: FastMCP) -> None:
    async with connect(server) as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}
    assert set(tools) == EXPECTED_TOOLS
    for tool in tools.values():
        assert tool.description
        assert tool.outputSchema is not None, tool.name
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint is True
    calc = tools["calculate_taxes"].inputSchema
    assert set(calc["required"]) == {"product_value", "origin_uf", "destination_uf"}
    assert calc["properties"]["regime"]["enum"] == ["lucro_real", "lucro_presumido"]


async def test_document_tools(server: FastMCP) -> None:
    async with connect(server) as session:
        cnpj = structured(await session.call_tool("validate_cnpj", {"cnpj": "12.ABC.345/01DE-35"}))
        invalid = structured(await session.call_tool("validate_cnpj", {"cnpj": "11222333000182"}))
        cpf = structured(await session.call_tool("validate_cpf", {"cpf": "529.982.247-25"}))
    assert cnpj["valid"] is True
    assert cnpj["alphanumeric"] is True
    assert invalid["valid"] is False
    assert "expected 81" in invalid["reason"]
    assert cpf["formatted"] == "529.982.247-25"


async def test_access_key_tool_and_error(server: FastMCP) -> None:
    async with connect(server) as session:
        data = structured(
            await session.call_tool("parse_nfe_access_key", {"access_key": SAMPLE_KEY})
        )
        bad = await session.call_tool("parse_nfe_access_key", {"access_key": "123"})
    assert data["valid"] is True
    assert data["uf"] == "SP"
    assert "exactly 44 digits" in error_text(bad)


async def test_parse_xml_tool(server: FastMCP, valid_xml: str) -> None:
    async with connect(server) as session:
        data = structured(await session.call_tool("parse_nfe_xml", {"xml": valid_xml}))
    assert data["emitter"]["name"].startswith("Indústria de Ferramentas Exemplo")
    assert len(data["items"]) == 3
    assert data["totals"]["invoice_total"] == "4318.48"  # Decimal is serialized as a string


async def test_parse_xml_rejects_xxe_and_oversize(server: FastMCP) -> None:
    xxe = '<!DOCTYPE NFe [<!ENTITY x SYSTEM "file:///etc/hosts">]><NFe>&x;</NFe>'
    huge = "<NFe>" + "x" * 250_000 + "</NFe>"  # the settings fixture limits XML to 200 kB
    async with connect(server) as session:
        xxe_result = await session.call_tool("parse_nfe_xml", {"xml": xxe})
        huge_result = await session.call_tool("parse_nfe_xml", {"xml": huge})
    assert "security reasons" in error_text(xxe_result)
    assert "byte limit" in error_text(huge_result)


async def test_consistency_tool(server: FastMCP, inconsistent_xml: str) -> None:
    async with connect(server) as session:
        data = structured(
            await session.call_tool("check_nfe_consistency", {"xml": inconsistent_xml})
        )
    assert data["consistent"] is False
    assert data["error_count"] == 4
    assert {f["code"] for f in data["findings"]} == {
        "ITEM_GROSS_VALUE",
        "ITEM_ICMS",
        "TOTAL_VIPI",
        "TOTAL_VNF",
    }


async def test_calculate_taxes_tool(server: FastMCP) -> None:
    args = {"product_value": 1000, "origin_uf": "SP", "destination_uf": "PE", "ncm": "84672100"}
    async with connect(server) as session:
        data = structured(await session.call_tool("calculate_taxes", args))
    taxes = {t["tax"]: t for t in data["taxes"]}
    assert taxes["ICMS"]["rate"] == "7.00"
    assert taxes["ICMS"]["amount"] == "70.00"
    assert taxes["IPI"]["amount"] == "65.00"
    assert data["rate_table_version"] == "2026.1-sample"
    assert "Do not use" in data["disclaimer"]


async def test_calculate_taxes_input_validation(server: FastMCP) -> None:
    base = {"origin_uf": "SP", "destination_uf": "SP"}
    async with connect(server) as session:
        negative = await session.call_tool("calculate_taxes", {**base, "product_value": -1})
        unknown_uf = await session.call_tool(
            "calculate_taxes", {**base, "product_value": 1, "origin_uf": "XX"}
        )
        rate = await session.call_tool(
            "calculate_taxes", {**base, "product_value": 1, "icms_rate": 150}
        )
    assert "product_value" in error_text(negative)
    assert "Unknown UF 'XX'" in error_text(unknown_uf)
    assert "icms_rate" in error_text(rate)


async def test_reform_tool(server: FastMCP) -> None:
    args = {"value": 10000, "origin_uf": "SP", "destination_uf": "SP", "first_year": 2032}
    async with connect(server) as session:
        data = structured(await session.call_tool("simulate_tax_reform", args))
    assert [y["year"] for y in data["years"]] == [2032, 2033]
    assert data["years"][-1]["effective_rate"] == "26.50"


async def test_resources(server: FastMCP) -> None:
    async with connect(server) as session:
        listed = {str(r.uri) for r in (await session.list_resources()).resources}
        templates = {
            t.uriTemplate for t in (await session.list_resource_templates()).resourceTemplates
        }
        texts: dict[str, str] = {}
        for uri in (
            "brtax://rates/current",
            "brtax://ufs",
            "brtax://ufs/pr",
            "brtax://samples/nfe/valid",
        ):
            contents = (await session.read_resource(AnyUrl(uri))).contents[0]
            assert isinstance(contents, TextResourceContents)
            texts[uri] = contents.text

    assert listed == {"brtax://rates/current", "brtax://ufs"}
    assert templates == {"brtax://ufs/{abbreviation}", "brtax://samples/nfe/{variant}"}
    assert json.loads(texts["brtax://rates/current"])["status"].startswith("ILLUSTRATIVE")
    assert len(json.loads(texts["brtax://ufs"])) == 27
    pr = json.loads(texts["brtax://ufs/pr"])
    assert pr["code"] == 41
    assert pr["internal_icms_rate"] == "19.50"
    assert "<NFe" in texts["brtax://samples/nfe/valid"]


async def test_prompts(server: FastMCP) -> None:
    async with connect(server) as session:
        prompts = {p.name for p in (await session.list_prompts()).prompts}
        audit = await session.get_prompt("audit_nfe", {"xml": "<NFe/>"})
        briefing = await session.get_prompt(
            "reform_impact_briefing", {"value": "5000", "origin_uf": "SP", "destination_uf": "BA"}
        )
    assert prompts == {"audit_nfe", "reform_impact_briefing"}
    audit_text = audit.messages[0].content
    assert isinstance(audit_text, TextContent)
    assert "check_nfe_consistency" in audit_text.text
    assert "<NFe/>" in audit_text.text
    briefing_text = briefing.messages[0].content
    assert isinstance(briefing_text, TextContent)
    assert "value=5000" in briefing_text.text
