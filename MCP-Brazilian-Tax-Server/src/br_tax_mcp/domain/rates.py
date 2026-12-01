"""Loading and querying the versioned rate table.

The table is a JSON file validated into `RateTable` at load time, so a malformed file fails
at startup instead of producing a wrong number later. The bundled file is illustrative
sample data (see its `status` and `disclaimer`); a different file can be supplied through
the `RATE_TABLE_PATH` setting.
"""

from __future__ import annotations

from decimal import Decimal
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.ufs import get_uf

BUNDLED_RATE_FILE = "sample-rates.v2026.1.json"
Regime = Literal["lucro_real", "lucro_presumido"]


class InterstateRates(BaseModel):
    default: Decimal
    south_southeast_to_north_northeast_midwest_es: Decimal
    imported_goods: Decimal


class IcmsRates(BaseModel):
    default_internal_rate: Decimal
    internal_rate_by_uf: dict[str, Decimal]
    interstate: InterstateRates
    imported_origin_codes: list[str]
    notes: str


class PisCofinsRates(BaseModel):
    pis: Decimal
    cofins: Decimal
    method: Literal["cumulative", "non-cumulative"]


class IpiNcmRate(BaseModel):
    rate: Decimal
    description: str


class IpiRates(BaseModel):
    default_rate: Decimal
    by_ncm: dict[str, IpiNcmRate]


class ReformYear(BaseModel):
    year: int
    cbs_rate: Decimal
    ibs_rate: Decimal
    icms_factor: Decimal = Field(description="Share of the current ICMS rate still charged.")
    pis_cofins_active: bool
    ipi_active: bool
    test_phase: bool
    note: str


class ReformRates(BaseModel):
    reference_rates: dict[str, Decimal]
    notes: str
    schedule: list[ReformYear]


class RateTable(BaseModel):
    version: str
    status: str
    disclaimer: str
    updated: str
    icms: IcmsRates
    pis_cofins: dict[Regime, PisCofinsRates]
    ipi: IpiRates
    reform: ReformRates

    def label(self) -> str:
        return f"rate_table:{self.version}"

    def internal_icms_rate(self, uf: str) -> Decimal:
        abbreviation = get_uf(uf).abbreviation
        return self.icms.internal_rate_by_uf.get(abbreviation, self.icms.default_internal_rate)

    def icms_rate(self, origin_uf: str, destination_uf: str, goods_origin: str) -> Decimal:
        """ICMS rate for a B2B sale: internal in the same UF, else the interstate rule."""
        origin, destination = get_uf(origin_uf), get_uf(destination_uf)
        if origin.code == destination.code:
            return self.internal_icms_rate(origin.abbreviation)
        if goods_origin in self.icms.imported_origin_codes:
            return self.icms.interstate.imported_goods
        reduced = origin.region in ("S", "SE") and origin.abbreviation != "ES"
        if reduced and (
            destination.region in ("N", "NE", "CO") or destination.abbreviation == "ES"
        ):
            return self.icms.interstate.south_southeast_to_north_northeast_midwest_es
        return self.icms.interstate.default

    def ipi_rate(self, ncm: str | None) -> Decimal:
        if ncm is None:
            return self.ipi.default_rate
        entry = self.ipi.by_ncm.get(ncm.replace(".", "").strip())
        return entry.rate if entry else self.ipi.default_rate

    def reform_year(self, year: int) -> ReformYear:
        for entry in self.reform.schedule:
            if entry.year == year:
                return entry
        years = [e.year for e in self.reform.schedule]
        raise FiscalInputError(
            f"Year {year} is outside the transition schedule ({min(years)}-{max(years)})."
        )


def load_rate_table(path: Path | None = None) -> RateTable:
    if path is None:
        text = files("br_tax_mcp.data").joinpath(BUNDLED_RATE_FILE).read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return RateTable.model_validate_json(text)


@cache
def bundled_rate_table() -> RateTable:
    return load_rate_table()
