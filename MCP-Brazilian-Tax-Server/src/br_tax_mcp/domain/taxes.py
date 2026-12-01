"""Item tax calculation (ICMS, IPI, PIS, COFINS) and the CBS/IBS transition simulation.

Both are deliberately simplified, deterministic models for a B2B sale of goods by a company
under the regular regime (not Simples Nacional). Each result lists the assumptions it made,
so a caller - human or LLM - can see what was and was not modelled. Money is `Decimal`,
rounded half-up to cents per tax, as on the NF-e.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field

from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.rates import RateTable, Regime

CENT = Decimal("0.01")
HUNDRED = Decimal(100)
ZERO = Decimal("0.00")


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def apply_rate(base: Decimal, rate: Decimal) -> Decimal:
    return money(base * rate / HUNDRED)


class ItemTaxInput(BaseModel):
    product_value: Decimal = Field(ge=0, description="vProd: quantity x unit price.")
    discount: Decimal = Field(default=ZERO, ge=0)
    freight: Decimal = Field(default=ZERO, ge=0)
    insurance: Decimal = Field(default=ZERO, ge=0)
    other_expenses: Decimal = Field(default=ZERO, ge=0)
    origin_uf: str
    destination_uf: str
    goods_origin: str = Field(default="0", description="ICMS origin code; 1, 2, 3, 8 = imported.")
    ncm: str | None = None
    regime: Regime = "lucro_real"
    final_consumer: bool = Field(
        default=False, description="Buyer uses the goods (not resale): IPI joins the ICMS base."
    )
    exclude_icms_from_pis_cofins_base: bool = Field(
        default=True, description="STF Tema 69: ICMS is excluded from the PIS/COFINS base."
    )
    icms_rate: Decimal | None = Field(default=None, ge=0, le=100)
    ipi_rate: Decimal | None = Field(default=None, ge=0, le=100)
    pis_rate: Decimal | None = Field(default=None, ge=0, le=100)
    cofins_rate: Decimal | None = Field(default=None, ge=0, le=100)


class TaxLine(BaseModel):
    tax: Literal["ICMS", "IPI", "PIS", "COFINS", "CBS", "IBS"]
    base: Decimal
    rate: Decimal = Field(description="Percent.")
    amount: Decimal
    rate_source: str = Field(description="'input' or the rate table version it came from.")


class ItemTaxResult(BaseModel):
    net_value: Decimal = Field(
        description="Product value + freight + insurance + other - discount."
    )
    taxes: list[TaxLine]
    total_taxes: Decimal
    item_total: Decimal = Field(description="Net value + IPI (IPI is charged on top; ICMS is not).")
    assumptions: list[str]
    rate_table_version: str
    disclaimer: str


def calculate_item_taxes(data: ItemTaxInput, table: RateTable) -> ItemTaxResult:
    net = data.product_value + data.freight + data.insurance + data.other_expenses - data.discount
    if net < 0:
        raise FiscalInputError("Discount is larger than product value plus expenses.")
    net = money(net)
    source = table.label()

    def pick(override: Decimal | None, default: Decimal) -> tuple[Decimal, str]:
        return (override, "input") if override is not None else (default, source)

    icms_rate, icms_src = pick(
        data.icms_rate, table.icms_rate(data.origin_uf, data.destination_uf, data.goods_origin)
    )
    ipi_rate, ipi_src = pick(data.ipi_rate, table.ipi_rate(data.ncm))
    regime = table.pis_cofins[data.regime]
    pis_rate, pis_src = pick(data.pis_rate, regime.pis)
    cofins_rate, cofins_src = pick(data.cofins_rate, regime.cofins)

    ipi = apply_rate(net, ipi_rate)
    icms_base = net + ipi if data.final_consumer else net
    icms = apply_rate(icms_base, icms_rate)
    contribution_base = net - icms if data.exclude_icms_from_pis_cofins_base else net
    pis = apply_rate(contribution_base, pis_rate)
    cofins = apply_rate(contribution_base, cofins_rate)

    lines = [
        TaxLine(tax="ICMS", base=icms_base, rate=icms_rate, amount=icms, rate_source=icms_src),
        TaxLine(tax="IPI", base=net, rate=ipi_rate, amount=ipi, rate_source=ipi_src),
        TaxLine(tax="PIS", base=contribution_base, rate=pis_rate, amount=pis, rate_source=pis_src),
        TaxLine(
            tax="COFINS",
            base=contribution_base,
            rate=cofins_rate,
            amount=cofins,
            rate_source=cofins_src,
        ),
    ]
    same_uf = data.origin_uf.upper() == data.destination_uf.upper()
    assumptions = [
        "Regular regime (not Simples Nacional); own ICMS only, no ST, FCP, DIFAL or benefits.",
        "ICMS is calculated 'por dentro' on the net value; IPI is added on top of it.",
        f"ICMS rate rule: {'internal rate of the UF' if same_uf else 'interstate rate'}.",
        f"PIS/COFINS {regime.method} method for {data.regime}.",
    ]
    if data.final_consumer:
        assumptions.append("IPI included in the ICMS base because the buyer is a final consumer.")
    if data.exclude_icms_from_pis_cofins_base:
        assumptions.append("ICMS excluded from the PIS/COFINS base (STF Tema 69).")
    return ItemTaxResult(
        net_value=net,
        taxes=lines,
        total_taxes=sum((line.amount for line in lines), ZERO),
        item_total=net + ipi,
        assumptions=assumptions,
        rate_table_version=table.version,
        disclaimer=table.disclaimer,
    )


class ReformYearResult(BaseModel):
    year: int
    taxes: list[TaxLine]
    test_phase: bool
    total_burden: Decimal = Field(
        description="Taxes actually borne; test-phase CBS/IBS are offset and excluded."
    )
    effective_rate: Decimal = Field(description="total_burden / value, percent.")
    change_vs_current: Decimal = Field(description="total_burden minus the pre-reform burden.")
    note: str


class ReformSimulation(BaseModel):
    value: Decimal
    current_burden: Decimal = Field(description="ICMS + IPI + PIS + COFINS under today's rules.")
    current_effective_rate: Decimal
    years: list[ReformYearResult]
    assumptions: list[str]
    rate_table_version: str
    disclaimer: str


def _rate_percent(part: Decimal, whole: Decimal) -> Decimal:
    return ZERO if whole == 0 else money(part / whole * HUNDRED)


def simulate_reform(
    *,
    value: Decimal,
    icms_rate: Decimal,
    ipi_rate: Decimal,
    regime: Regime,
    table: RateTable,
    first_year: int = 2026,
    last_year: int = 2033,
) -> ReformSimulation:
    """Project the taxes on one operation of `value` across the transition schedule."""
    if value <= 0:
        raise FiscalInputError("Value must be greater than zero.")
    if first_year > last_year:
        raise FiscalInputError("first_year must not be after last_year.")
    value = money(value)
    source = table.label()
    pis_cofins = table.pis_cofins[regime]

    def legacy(icms_factor: Decimal, pis_cofins_on: bool, ipi_on: bool) -> list[TaxLine]:
        icms_effective = icms_rate * icms_factor
        icms = apply_rate(value, icms_effective)
        base = value - icms
        lines = [
            TaxLine(tax="ICMS", base=value, rate=icms_effective, amount=icms, rate_source=source)
        ]
        if ipi_on:
            lines.append(
                TaxLine(
                    tax="IPI",
                    base=value,
                    rate=ipi_rate,
                    amount=apply_rate(value, ipi_rate),
                    rate_source=source,
                )
            )
        if pis_cofins_on:
            lines.append(
                TaxLine(
                    tax="PIS",
                    base=base,
                    rate=pis_cofins.pis,
                    amount=apply_rate(base, pis_cofins.pis),
                    rate_source=source,
                )
            )
            lines.append(
                TaxLine(
                    tax="COFINS",
                    base=base,
                    rate=pis_cofins.cofins,
                    amount=apply_rate(base, pis_cofins.cofins),
                    rate_source=source,
                )
            )
        return lines

    current = legacy(Decimal(1), pis_cofins_on=True, ipi_on=True)
    current_burden = sum((line.amount for line in current), ZERO)

    years: list[ReformYearResult] = []
    for year in range(first_year, last_year + 1):
        entry = table.reform_year(year)
        lines = legacy(entry.icms_factor, entry.pis_cofins_active, entry.ipi_active)
        legacy_total = sum((line.amount for line in lines), ZERO)
        excluded = sum((ln.amount for ln in lines if ln.tax in ("ICMS", "PIS", "COFINS")), ZERO)
        new_base = value - excluded
        new = [
            TaxLine(
                tax="CBS",
                base=new_base,
                rate=entry.cbs_rate,
                amount=apply_rate(new_base, entry.cbs_rate),
                rate_source=source,
            ),
            TaxLine(
                tax="IBS",
                base=new_base,
                rate=entry.ibs_rate,
                amount=apply_rate(new_base, entry.ibs_rate),
                rate_source=source,
            ),
        ]
        new_total = sum((line.amount for line in new), ZERO)
        burden = legacy_total if entry.test_phase else legacy_total + new_total
        years.append(
            ReformYearResult(
                year=year,
                taxes=lines + new,
                test_phase=entry.test_phase,
                total_burden=burden,
                effective_rate=_rate_percent(burden, value),
                change_vs_current=burden - current_burden,
                note=entry.note,
            )
        )

    return ReformSimulation(
        value=value,
        current_burden=current_burden,
        current_effective_rate=_rate_percent(current_burden, value),
        years=years,
        assumptions=[
            "Price held constant: only the taxes on the same operation value change.",
            "ICMS and IPI on the full value; PIS/COFINS base excludes ICMS (STF Tema 69).",
            "CBS/IBS base is the value minus ICMS, PIS and COFINS of the same year "
            "(simplified transition base); CBS/IBS are not included in their own base.",
            "Gross taxes charged on this operation. Input credits are not modelled, so this "
            "is not the net cost to either party (CBS/IBS are designed with broad credits).",
            "No rate reductions, specific regimes, Imposto Seletivo or ZFM exceptions.",
            f"Reference rates (assumed): CBS {table.reform.reference_rates.get('cbs')}%, "
            f"IBS {table.reform.reference_rates.get('ibs')}%.",
        ],
        rate_table_version=table.version,
        disclaimer=table.disclaimer,
    )
