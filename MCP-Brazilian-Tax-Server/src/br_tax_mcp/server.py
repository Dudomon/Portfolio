"""MCP layer: tools, resources and prompts over the fiscal domain.

This module only translates between MCP and the domain: it declares typed parameters (which
become each tool's JSON input schema), returns domain models (which become the structured
output and output schema), and maps domain errors to tool errors an LLM can act on.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from importlib.resources import files
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.prompts.base import Message, UserMessage
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from br_tax_mcp import __version__
from br_tax_mcp.config import Settings
from br_tax_mcp.domain import documents
from br_tax_mcp.domain.access_key import AccessKeyInfo, parse_access_key
from br_tax_mcp.domain.consistency import ConsistencyReport, check_consistency
from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.nfe_xml import NFeDocument, parse_nfe
from br_tax_mcp.domain.rates import RateTable, Regime, bundled_rate_table, load_rate_table
from br_tax_mcp.domain.taxes import (
    ItemTaxInput,
    ItemTaxResult,
    ReformSimulation,
    calculate_item_taxes,
    simulate_reform,
)
from br_tax_mcp.domain.ufs import UFS, get_uf

logger = logging.getLogger("br_tax_mcp.tools")

SAMPLE_FILES = {
    "valid": "nfe-synthetic-valid.xml",
    "inconsistent": "nfe-synthetic-inconsistent.xml",
}

INSTRUCTIONS = """\
Brazilian fiscal tools (NF-e, CNPJ/CPF, ICMS/IPI/PIS/COFINS, CBS/IBS transition).
All tools are deterministic and read-only. Tax rates come from a versioned rate table that is
ILLUSTRATIVE SAMPLE DATA, not legal rates: always pass the table version and disclaimer on
to the user when you report calculated amounts. Read brtax://rates/current for the table.
To audit an NF-e, call check_nfe_consistency (it parses the XML itself); use parse_nfe_xml
when you need the full typed content."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

Money = Annotated[Decimal, Field(ge=0, le=Decimal("1e12"))]
Rate = Annotated[Decimal | None, Field(ge=0, le=100, description="Percent; omit to use the table.")]
UF = Annotated[str, Field(min_length=2, max_length=2, description="Two-letter UF, e.g. SP.")]


def sample_xml(name: Literal["valid", "inconsistent"]) -> str:
    return files("br_tax_mcp.data.samples").joinpath(SAMPLE_FILES[name]).read_text("utf-8")


@contextmanager
def tool_call(tool: str, **fields: object) -> Iterator[None]:
    """Log one tool invocation and turn exceptions into caller-appropriate tool errors."""
    started = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except FiscalInputError as exc:
        outcome = "invalid_input"
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        outcome = "internal_error"
        reference = uuid.uuid4().hex[:12]
        logger.exception("tool failed", extra={"tool": tool, "reference": reference})
        raise ToolError(
            f"Internal error (reference {reference}); this is not an input problem."
        ) from exc
    finally:
        logger.info(
            "tool call",
            extra={
                "event": "tool_call",
                "tool": tool,
                "outcome": outcome,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                **fields,
            },
        )


def _transport_security(settings: Settings) -> TransportSecuritySettings | None:
    if not settings.mcp_allowed_hosts:
        return None  # FastMCP enables localhost-only protection itself for 127.0.0.1/localhost.
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", *settings.mcp_allowed_hosts],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*"],
    )


def build_server(settings: Settings | None = None) -> FastMCP:
    settings = settings or Settings(_env_file=None)
    table: RateTable = (
        load_rate_table(settings.rate_table_path)
        if settings.rate_table_path
        else bundled_rate_table()
    )
    mcp = FastMCP(
        name="br-tax-mcp",
        instructions=INSTRUCTIONS,
        host=settings.mcp_host,
        port=settings.mcp_port,
        streamable_http_path=settings.mcp_path,
        log_level=settings.log_level,
        transport_security=_transport_security(settings),
        # JSON-escaped XML is larger than the raw document; leave headroom over the XML limit.
        max_request_body_size=settings.max_xml_bytes * 3,
    )
    # FastMCP has no `version` argument and would report the SDK's version in serverInfo.
    mcp._mcp_server.version = __version__

    # ---------------------------------------------------------------- tools
    @mcp.tool(title="Validate CNPJ", annotations=READ_ONLY)
    def validate_cnpj(
        cnpj: Annotated[
            str,
            Field(
                max_length=32,
                description="CNPJ with or without punctuation; numeric or alphanumeric "
                "(e.g. 11.222.333/0001-81 or 12.ABC.345/01DE-35).",
            ),
        ],
    ) -> documents.DocumentValidation:
        """Validate a CNPJ's check digits, including the alphanumeric CNPJ format
        (IN RFB 2.229/2024). Returns valid=false with a reason instead of failing."""
        with tool_call("validate_cnpj"):
            return documents.validate_cnpj(cnpj)

    @mcp.tool(title="Validate CPF", annotations=READ_ONLY)
    def validate_cpf(
        cpf: Annotated[str, Field(max_length=32, description="CPF, punctuation optional.")],
    ) -> documents.DocumentValidation:
        """Validate a CPF's check digits. Returns valid=false with a reason instead of failing."""
        with tool_call("validate_cpf"):
            return documents.validate_cpf(cpf)

    @mcp.tool(title="Parse NF-e access key", annotations=READ_ONLY)
    def parse_nfe_access_key(
        access_key: Annotated[
            str, Field(max_length=64, description="44-digit chave de acesso; spaces allowed.")
        ],
    ) -> AccessKeyInfo:
        """Decode an NF-e/NFC-e access key into UF, year-month, emitter CNPJ/CPF, model,
        series, number, emission type and numeric code, and verify its mod-11 check digit.
        Every problem found is listed in `issues`."""
        with tool_call("parse_nfe_access_key"):
            return parse_access_key(access_key)

    @mcp.tool(title="Parse NF-e XML", annotations=READ_ONLY)
    def parse_nfe_xml(
        xml: Annotated[str, Field(description="NF-e XML (<NFe> or <nfeProc>), layout 4.00.")],
    ) -> NFeDocument:
        """Extract identification, emitter, recipient, items (with ICMS, IPI, PIS and COFINS)
        and declared totals from an NF-e XML. DTDs and entities are rejected."""
        with tool_call("parse_nfe_xml", input_bytes=len(xml.encode())):
            return parse_nfe(xml, max_bytes=settings.max_xml_bytes)

    @mcp.tool(title="Check NF-e consistency", annotations=READ_ONLY)
    def check_nfe_consistency(
        xml: Annotated[str, Field(description="NF-e XML (<NFe> or <nfeProc>), layout 4.00.")],
        tolerance: Annotated[
            Decimal, Field(ge=0, le=1, description="Allowed difference per value, in BRL.")
        ] = Decimal("0.01"),
    ) -> ConsistencyReport:
        """Recompute item values, item taxes (base x rate), ICMSTot totals and vNF from the
        items and report every mismatch with the declared values. Also checks the access key
        against the ide fields and validates emitter and recipient CNPJ/CPF."""
        with tool_call("check_nfe_consistency", input_bytes=len(xml.encode())):
            return check_consistency(parse_nfe(xml, max_bytes=settings.max_xml_bytes), tolerance)

    @mcp.tool(title="Calculate item taxes", annotations=READ_ONLY)
    def calculate_taxes(  # noqa: PLR0913, PLR0917 - parameters are the tool input schema
        product_value: Annotated[Money, Field(description="vProd: quantity x unit price, BRL.")],
        origin_uf: UF,
        destination_uf: UF,
        discount: Money = Decimal(0),
        freight: Money = Decimal(0),
        insurance: Money = Decimal(0),
        other_expenses: Money = Decimal(0),
        goods_origin: Annotated[
            str, Field(pattern=r"^[0-8]$", description="ICMS origin code 0-8; 1, 2, 3, 8 imported.")
        ] = "0",
        ncm: Annotated[str | None, Field(pattern=r"^\d{4}\.?\d{2}\.?\d{2}$")] = None,
        regime: Regime = "lucro_real",
        final_consumer: bool = False,
        exclude_icms_from_pis_cofins_base: bool = True,
        icms_rate: Rate = None,
        ipi_rate: Rate = None,
        pis_rate: Rate = None,
        cofins_rate: Rate = None,
    ) -> ItemTaxResult:
        """Calculate ICMS, IPI, PIS and COFINS for one item of a B2B goods sale. Rates not
        given are taken from the illustrative rate table (ICMS by origin/destination UF, IPI
        by NCM, PIS/COFINS by regime). The result states its assumptions and table version."""
        with tool_call("calculate_taxes"):
            data = ItemTaxInput(
                product_value=product_value,
                discount=discount,
                freight=freight,
                insurance=insurance,
                other_expenses=other_expenses,
                origin_uf=origin_uf,
                destination_uf=destination_uf,
                goods_origin=goods_origin,
                ncm=ncm,
                regime=regime,
                final_consumer=final_consumer,
                exclude_icms_from_pis_cofins_base=exclude_icms_from_pis_cofins_base,
                icms_rate=icms_rate,
                ipi_rate=ipi_rate,
                pis_rate=pis_rate,
                cofins_rate=cofins_rate,
            )
            return calculate_item_taxes(data, table)

    @mcp.tool(title="Simulate CBS/IBS transition", annotations=READ_ONLY)
    def simulate_tax_reform(
        value: Annotated[Money, Field(gt=0, description="Operation value in BRL.")],
        origin_uf: UF,
        destination_uf: UF,
        regime: Regime = "lucro_real",
        ncm: Annotated[str | None, Field(pattern=r"^\d{4}\.?\d{2}\.?\d{2}$")] = None,
        icms_rate: Rate = None,
        ipi_rate: Rate = None,
        first_year: Annotated[int, Field(ge=2026, le=2033)] = 2026,
        last_year: Annotated[int, Field(ge=2026, le=2033)] = 2033,
    ) -> ReformSimulation:
        """Project ICMS, IPI, PIS, COFINS, CBS and IBS on one operation for each year of the
        2026-2033 transition, with the change against today's burden. Uses assumed reference
        rates from the illustrative table; see `assumptions` in the result."""
        with tool_call("simulate_tax_reform"):
            return simulate_reform(
                value=value,
                icms_rate=icms_rate
                if icms_rate is not None
                else table.icms_rate(origin_uf, destination_uf, "0"),
                ipi_rate=ipi_rate if ipi_rate is not None else table.ipi_rate(ncm),
                regime=regime,
                table=table,
                first_year=first_year,
                last_year=last_year,
            )

    # ------------------------------------------------------------ resources
    @mcp.resource(
        "brtax://rates/current",
        name="rate-table",
        title="Rate table (illustrative sample data)",
        description="The versioned rate table used by the calculation tools. Sample data, "
        "not authoritative legal rates.",
        mime_type="application/json",
    )
    def rate_table() -> str:
        return table.model_dump_json(indent=2)

    @mcp.resource(
        "brtax://ufs",
        name="uf-table",
        title="Federative units",
        description="The 27 UFs with IBGE code (cUF), name and region.",
        mime_type="application/json",
    )
    def uf_table() -> str:
        return json.dumps([uf.model_dump() for uf in UFS], ensure_ascii=False, indent=2)

    @mcp.resource(
        "brtax://ufs/{abbreviation}",
        name="uf",
        title="One federative unit",
        description="One UF with its IBGE code and the illustrative internal ICMS rate.",
        mime_type="application/json",
    )
    def uf_detail(abbreviation: str) -> str:
        uf = get_uf(abbreviation)
        return json.dumps(
            {
                **uf.model_dump(),
                "internal_icms_rate": str(table.internal_icms_rate(uf.abbreviation)),
                "rate_table_version": table.version,
            },
            ensure_ascii=False,
        )

    @mcp.resource(
        "brtax://samples/nfe/{variant}",
        name="sample-nfe",
        title="Synthetic NF-e sample",
        description="Synthetic NF-e XML for demos: 'valid' or 'inconsistent' (has planted "
        "errors). Fictitious companies; no real taxpayer data.",
        mime_type="application/xml",
    )
    def sample_nfe(variant: str) -> str:
        if variant not in SAMPLE_FILES:
            raise FiscalInputError("variant must be 'valid' or 'inconsistent'.")
        return sample_xml(variant)  # type: ignore[arg-type]

    # -------------------------------------------------------------- prompts
    @mcp.prompt(title="Audit an NF-e")
    def audit_nfe(xml: str) -> list[Message]:
        """Audit an NF-e XML: consistency, parties and a plain-language summary."""
        return [
            UserMessage(
                "You are reviewing a Brazilian NF-e for an accounts-payable analyst.\n"
                "1. Call check_nfe_consistency with the XML below.\n"
                "2. Call parse_nfe_xml for the emitter, recipient and items.\n"
                "3. Report: who issued it to whom, the invoice total, each finding with its "
                "location and the size of the difference, and whether it is safe to book.\n"
                "Only state values that the tools returned. Do not guess tax rules.\n\n"
                f"<nfe_xml>\n{xml}\n</nfe_xml>"
            )
        ]

    @mcp.prompt(title="Tax reform impact briefing")
    def reform_impact_briefing(
        value: str, origin_uf: str, destination_uf: str, regime: str = "lucro_real"
    ) -> list[Message]:
        """Explain how the CBS/IBS transition changes the taxes on one operation."""
        return [
            UserMessage(
                "Prepare a short briefing for a finance manager on how the 2026-2033 CBS/IBS "
                "transition affects one operation.\n"
                f"Call simulate_tax_reform with value={value}, origin_uf={origin_uf}, "
                f"destination_uf={destination_uf}, regime={regime}.\n"
                "Summarize the current burden, the years with the largest change, and what "
                "happens in 2026 (test phase) and 2033. Present a year-by-year table. State "
                "clearly that the rates are illustrative sample data from the rate table "
                "version returned, and list the simulation's assumptions."
            )
        ]

    # --------------------------------------------------------------- health
    @mcp.custom_route("/healthz", methods=["GET"])  # type: ignore[untyped-decorator]  # SDK decorator is unannotated
    async def healthz(_: Request) -> Response:
        return JSONResponse({"status": "ok", "version": __version__, "rate_table": table.version})

    return mcp
