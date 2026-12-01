from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.rates import RateTable, load_rate_table
from br_tax_mcp.domain.taxes import ItemTaxInput, TaxLine, calculate_item_taxes, simulate_reform


def amounts(lines: list[TaxLine]) -> dict[str, Decimal]:
    return {line.tax: line.amount for line in lines}


def test_rate_table_is_labelled_illustrative(table: RateTable) -> None:
    assert "ILLUSTRATIVE" in table.status
    assert "Do not use" in table.disclaimer
    assert table.version == "2026.1-sample"
    assert [y.year for y in table.reform.schedule] == list(range(2026, 2034))


@pytest.mark.parametrize(
    ("origin", "destination", "goods_origin", "expected"),
    [
        ("SP", "SP", "0", "18.00"),
        ("PR", "PR", "0", "19.50"),
        ("BA", "BA", "0", "18.00"),  # default internal rate
        ("SP", "PE", "0", "7.00"),
        ("SP", "ES", "0", "7.00"),
        ("ES", "SP", "0", "12.00"),
        ("PE", "SP", "0", "12.00"),
        ("SP", "RJ", "0", "12.00"),
        ("SP", "PE", "1", "4.00"),
    ],
)
def test_icms_rate_rules(
    table: RateTable, origin: str, destination: str, goods_origin: str, expected: str
) -> None:
    assert table.icms_rate(origin, destination, goods_origin) == Decimal(expected)


def test_unknown_uf(table: RateTable) -> None:
    with pytest.raises(FiscalInputError, match="Unknown UF 'XX'"):
        table.icms_rate("XX", "SP", "0")


def test_item_taxes_from_table(table: RateTable) -> None:
    result = calculate_item_taxes(
        ItemTaxInput(
            product_value=Decimal("1000.00"),
            freight=Decimal("50.00"),
            discount=Decimal("50.00"),
            origin_uf="SP",
            destination_uf="SP",
            ncm="8467.21.00",
        ),
        table,
    )
    assert result.net_value == Decimal("1000.00")
    taxes = amounts(result.taxes)
    assert taxes["ICMS"] == Decimal("180.00")  # 18% internal SP
    assert taxes["IPI"] == Decimal("65.00")  # 6.5% sample NCM rate
    assert taxes["PIS"] == Decimal("13.53")  # 1.65% of (1000 - 180)
    assert taxes["COFINS"] == Decimal("62.32")  # 7.6% of 820
    assert result.item_total == Decimal("1065.00")
    assert result.total_taxes == sum(taxes.values())
    assert all(line.rate_source == "rate_table:2026.1-sample" for line in result.taxes)
    assert result.disclaimer == table.disclaimer


def test_item_taxes_with_overrides_and_flags(table: RateTable) -> None:
    result = calculate_item_taxes(
        ItemTaxInput(
            product_value=Decimal("1000"),
            origin_uf="SP",
            destination_uf="SP",
            icms_rate=Decimal("12"),
            ipi_rate=Decimal("10"),
            regime="lucro_presumido",
            final_consumer=True,
            exclude_icms_from_pis_cofins_base=False,
        ),
        table,
    )
    taxes = amounts(result.taxes)
    assert taxes["IPI"] == Decimal("100.00")
    assert taxes["ICMS"] == Decimal("132.00")  # IPI joins the ICMS base for final consumer
    assert taxes["PIS"] == Decimal("6.50")  # 0.65% cumulative on the full value
    assert taxes["COFINS"] == Decimal("30.00")
    sources = {line.tax: line.rate_source for line in result.taxes}
    assert sources["ICMS"] == "input"
    assert sources["PIS"].startswith("rate_table:")


def test_discount_larger_than_value(table: RateTable) -> None:
    with pytest.raises(FiscalInputError, match="Discount"):
        calculate_item_taxes(
            ItemTaxInput(
                product_value=Decimal(10), discount=Decimal(20), origin_uf="SP", destination_uf="SP"
            ),
            table,
        )


def test_reform_simulation(table: RateTable) -> None:
    sim = simulate_reform(
        value=Decimal("10000"),
        icms_rate=Decimal("18"),
        ipi_rate=Decimal("0"),
        regime="lucro_real",
        table=table,
    )
    assert sim.current_burden == Decimal("2558.50")  # ICMS 1800 + PIS 135.30 + COFINS 623.20
    by_year = {y.year: y for y in sim.years}
    assert sorted(by_year) == list(range(2026, 2034))

    test_year = by_year[2026]
    assert test_year.test_phase
    assert test_year.change_vs_current == Decimal("0.00")  # CBS/IBS offset in the test year
    assert {line.tax for line in test_year.taxes} == {"ICMS", "IPI", "PIS", "COFINS", "CBS", "IBS"}

    final = amounts(by_year[2033].taxes)
    assert set(final) == {"ICMS", "CBS", "IBS"}
    assert final["ICMS"] == Decimal("0.00")
    assert final["CBS"] == Decimal("880.00")
    assert final["IBS"] == Decimal("1770.00")
    assert by_year[2033].effective_rate == Decimal("26.50")

    icms_by_year = [amounts(by_year[y].taxes)["ICMS"] for y in range(2029, 2033)]
    assert icms_by_year == [
        Decimal("1620.00"),
        Decimal("1440.00"),
        Decimal("1260.00"),
        Decimal("1080.00"),
    ]


def test_reform_year_range(table: RateTable) -> None:
    sim = simulate_reform(
        value=Decimal(100),
        icms_rate=Decimal(12),
        ipi_rate=Decimal(0),
        regime="lucro_real",
        table=table,
        first_year=2029,
        last_year=2030,
    )
    assert [y.year for y in sim.years] == [2029, 2030]
    with pytest.raises(FiscalInputError, match="outside the transition schedule"):
        simulate_reform(
            value=Decimal(100),
            icms_rate=Decimal(12),
            ipi_rate=Decimal(0),
            regime="lucro_real",
            table=table,
            first_year=2025,
            last_year=2026,
        )


def test_custom_rate_table_file(tmp_path: Path, table: RateTable) -> None:
    custom = table.model_copy(deep=True)
    custom.version = "custom-1"
    path = tmp_path / "rates.json"
    path.write_text(custom.model_dump_json(), encoding="utf-8")
    assert load_rate_table(path).version == "custom-1"
