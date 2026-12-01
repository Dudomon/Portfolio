"""CNPJ and CPF validation.

Both use mod-11 check digits. The CNPJ implementation also accepts the alphanumeric format
introduced by Receita Federal (IN RFB 2.229/2024, issued from July 2026): the first 12
positions may be digits or uppercase letters, the last two are always numeric check digits,
and each character is valued as its ASCII code minus 48 (so '0'..'9' are 0..9 and 'A' is 17).
For an all-digit CNPJ this reduces exactly to the classic algorithm.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

_CNPJ_WEIGHTS = (2, 3, 4, 5, 6, 7, 8, 9)
_CNPJ_BODY = re.compile(r"^[0-9A-Z]{12}$")
_CNPJ_FULL = re.compile(r"^[0-9A-Z]{12}[0-9]{2}$")
_FORMATTING = re.compile(r"[.\-/\s]")


class DocumentValidation(BaseModel):
    """Result of validating a CNPJ or CPF. `valid=False` is a normal outcome, not an error."""

    document_type: Literal["CNPJ", "CPF"]
    input: str
    normalized: str | None = Field(
        description="Input without punctuation and uppercased, when it has the right shape."
    )
    formatted: str | None = Field(description="Canonical punctuation, only when valid.")
    valid: bool
    alphanumeric: bool = Field(
        default=False, description="True for the alphanumeric CNPJ format (IN RFB 2.229/2024)."
    )
    reason: str | None = Field(default=None, description="Why the document is invalid.")


def _mod11_digit(values: list[int], weights: list[int]) -> int:
    remainder = sum(v * w for v, w in zip(values, weights, strict=True)) % 11
    return 0 if remainder < 2 else 11 - remainder  # noqa: PLR2004 - the mod-11 rule itself


def _cnpj_value(char: str) -> int:
    return ord(char) - 48


def cnpj_check_digits(body: str) -> str:
    """Return the two check digits for a 12-character CNPJ body (numeric or alphanumeric)."""
    body = body.upper()
    if not _CNPJ_BODY.match(body):
        raise ValueError("CNPJ body must be 12 characters, digits or uppercase letters")
    values = [_cnpj_value(c) for c in body]
    for _ in range(2):
        weights = [_CNPJ_WEIGHTS[i % 8] for i in range(len(values))][::-1]
        values.append(_mod11_digit(values, weights))
    return f"{values[-2]}{values[-1]}"


def normalize_document(raw: str) -> str:
    return _FORMATTING.sub("", raw.strip()).upper()


def format_cnpj(cnpj: str) -> str:
    return f"{cnpj[:2]}.{cnpj[2:5]}.{cnpj[5:8]}/{cnpj[8:12]}-{cnpj[12:]}"


def format_cpf(cpf: str) -> str:
    return f"{cpf[:3]}.{cpf[3:6]}.{cpf[6:9]}-{cpf[9:]}"


def validate_cnpj(raw: str) -> DocumentValidation:
    normalized = normalize_document(raw)

    def invalid(reason: str, shaped: bool = False) -> DocumentValidation:
        return DocumentValidation(
            document_type="CNPJ",
            input=raw,
            normalized=normalized if shaped else None,
            formatted=None,
            valid=False,
            alphanumeric=shaped and not normalized.isdigit(),
            reason=reason,
        )

    if len(normalized) != 14:  # noqa: PLR2004
        return invalid(
            f"CNPJ must have 14 characters after removing punctuation, got {len(normalized)}."
        )
    if not _CNPJ_FULL.match(normalized):
        return invalid(
            "CNPJ positions 1-12 must be digits or letters A-Z and positions 13-14 must be "
            "digits (check digits)."
        )
    if len(set(normalized)) == 1:
        return invalid("CNPJ made of one repeated character is not valid.", shaped=True)
    expected = cnpj_check_digits(normalized[:12])
    if normalized[12:] != expected:
        return invalid(
            f"Check digits do not match: expected {expected}, got {normalized[12:]}.", shaped=True
        )
    return DocumentValidation(
        document_type="CNPJ",
        input=raw,
        normalized=normalized,
        formatted=format_cnpj(normalized),
        valid=True,
        alphanumeric=not normalized.isdigit(),
    )


def cpf_check_digits(body: str) -> str:
    """Return the two check digits for a 9-digit CPF body."""
    if not (len(body) == 9 and body.isdigit()):  # noqa: PLR2004
        raise ValueError("CPF body must be 9 digits")
    values = [int(c) for c in body]
    for _ in range(2):
        weights = list(range(len(values) + 1, 1, -1))
        values.append(_mod11_digit(values, weights))
    return f"{values[-2]}{values[-1]}"


def validate_cpf(raw: str) -> DocumentValidation:
    normalized = normalize_document(raw)

    def invalid(reason: str, shaped: bool = False) -> DocumentValidation:
        return DocumentValidation(
            document_type="CPF",
            input=raw,
            normalized=normalized if shaped else None,
            formatted=None,
            valid=False,
            reason=reason,
        )

    if len(normalized) != 11 or not normalized.isdigit():  # noqa: PLR2004
        return invalid("CPF must have exactly 11 digits after removing punctuation.")
    if len(set(normalized)) == 1:
        return invalid("CPF made of one repeated digit is not valid.", shaped=True)
    expected = cpf_check_digits(normalized[:9])
    if normalized[9:] != expected:
        return invalid(
            f"Check digits do not match: expected {expected}, got {normalized[9:]}.", shaped=True
        )
    return DocumentValidation(
        document_type="CPF",
        input=raw,
        normalized=normalized,
        formatted=format_cpf(normalized),
        valid=True,
    )
