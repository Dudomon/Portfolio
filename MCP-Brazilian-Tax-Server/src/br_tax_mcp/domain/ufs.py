"""Brazilian federative units with their IBGE codes and regions.

IBGE codes are the `cUF` values used in NF-e access keys and XML. They are public, stable
reference data, unlike tax rates.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from br_tax_mcp.domain.errors import FiscalInputError

Region = Literal["N", "NE", "CO", "SE", "S"]


class FederativeUnit(BaseModel):
    code: int
    abbreviation: str
    name: str
    region: Region


_UFS: tuple[tuple[int, str, str, Region], ...] = (
    (11, "RO", "Rondônia", "N"),
    (12, "AC", "Acre", "N"),
    (13, "AM", "Amazonas", "N"),
    (14, "RR", "Roraima", "N"),
    (15, "PA", "Pará", "N"),
    (16, "AP", "Amapá", "N"),
    (17, "TO", "Tocantins", "N"),
    (21, "MA", "Maranhão", "NE"),
    (22, "PI", "Piauí", "NE"),
    (23, "CE", "Ceará", "NE"),
    (24, "RN", "Rio Grande do Norte", "NE"),
    (25, "PB", "Paraíba", "NE"),
    (26, "PE", "Pernambuco", "NE"),
    (27, "AL", "Alagoas", "NE"),
    (28, "SE", "Sergipe", "NE"),
    (29, "BA", "Bahia", "NE"),
    (31, "MG", "Minas Gerais", "SE"),
    (32, "ES", "Espírito Santo", "SE"),
    (33, "RJ", "Rio de Janeiro", "SE"),
    (35, "SP", "São Paulo", "SE"),
    (41, "PR", "Paraná", "S"),
    (42, "SC", "Santa Catarina", "S"),
    (43, "RS", "Rio Grande do Sul", "S"),
    (50, "MS", "Mato Grosso do Sul", "CO"),
    (51, "MT", "Mato Grosso", "CO"),
    (52, "GO", "Goiás", "CO"),
    (53, "DF", "Distrito Federal", "CO"),
)

UFS: tuple[FederativeUnit, ...] = tuple(
    FederativeUnit(code=c, abbreviation=a, name=n, region=r) for c, a, n, r in _UFS
)
_BY_CODE = {uf.code: uf for uf in UFS}
_BY_ABBREVIATION = {uf.abbreviation: uf for uf in UFS}


def uf_by_code(code: int) -> FederativeUnit | None:
    return _BY_CODE.get(code)


def get_uf(abbreviation: str) -> FederativeUnit:
    """Look up a UF by its two-letter abbreviation, case-insensitively."""
    uf = _BY_ABBREVIATION.get(abbreviation.strip().upper())
    if uf is None:
        raise FiscalInputError(
            f"Unknown UF {abbreviation!r}. Use a two-letter abbreviation such as SP, RJ or MG."
        )
    return uf
