"""NF-e / NFC-e access key (chave de acesso).

Layout of the 44 digits (MOC, layout 4.00):

    cUF(2) AAMM(4) CNPJ/CPF(14) mod(2) serie(3) nNF(9) tpEmis(1) cNF(8) cDV(1)

The check digit is mod 11 over the first 43 digits with weights 2..9 repeated from the
right; a remainder of 0 or 1 gives 0. An individual emitter puts its CPF in the document
field, left-padded with zeros.

Scope note: the alphanumeric CNPJ will also reach the access key (NT 2025.001). This module
accepts digits only; see the README for why.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from br_tax_mcp.domain.documents import validate_cnpj, validate_cpf
from br_tax_mcp.domain.errors import FiscalInputError
from br_tax_mcp.domain.ufs import uf_by_code

ACCESS_KEY_LENGTH = 44

MODELS = {"55": "NF-e (modelo 55)", "65": "NFC-e (modelo 65)"}
EMISSION_TYPES = {
    "1": "Normal",
    "2": "Contingência FS-IA",
    "3": "Contingência SCAN (descontinuada)",
    "4": "Contingência EPEC",
    "5": "Contingência FS-DA",
    "6": "Contingência SVC-AN",
    "7": "Contingência SVC-RS",
    "9": "Contingência off-line NFC-e",
}


class AccessKeyInfo(BaseModel):
    """Fields decoded from an access key, with every problem found listed in `issues`."""

    access_key: str
    valid: bool = Field(description="True only when `issues` is empty.")
    issues: list[str]
    uf_code: str
    uf: str | None = Field(description="UF abbreviation, null when the code is unknown.")
    year_month: str = Field(description="AAMM as YYYY-MM.")
    emitter_document: str
    emitter_document_type: Literal["CNPJ", "CPF", "unknown"]
    emitter_document_valid: bool
    model: str
    model_description: str | None
    series: int
    number: int
    emission_type: str
    emission_type_description: str | None
    numeric_code: str = Field(description="cNF, the random 8-digit code chosen by the emitter.")
    check_digit: int
    expected_check_digit: int


def access_key_check_digit(first_43: str) -> int:
    if len(first_43) != ACCESS_KEY_LENGTH - 1 or not first_43.isdigit():
        raise ValueError("expected the first 43 digits of an access key")
    total = sum(int(d) * (2 + i % 8) for i, d in enumerate(reversed(first_43)))
    remainder = total % 11
    return 0 if remainder < 2 else 11 - remainder  # noqa: PLR2004


def build_access_key(
    *,
    uf_code: int,
    year: int,
    month: int,
    cnpj: str,
    model: str,
    series: int,
    number: int,
    emission_type: str,
    numeric_code: str,
) -> str:
    """Assemble a key and append its check digit (used to build synthetic samples)."""
    body = (
        f"{uf_code:02d}{year % 100:02d}{month:02d}{cnpj:>014}{model}{series:03d}"
        f"{number:09d}{emission_type}{numeric_code:>08}"
    )
    return body + str(access_key_check_digit(body))


def parse_access_key(raw: str) -> AccessKeyInfo:
    key = "".join(raw.split()).removeprefix("NFe")
    if len(key) != ACCESS_KEY_LENGTH or not key.isdigit():
        raise FiscalInputError(
            f"An access key has exactly 44 digits (spaces and an 'NFe' prefix are ignored); "
            f"got {len(key)} characters" + ("" if key.isdigit() else " including non-digits") + "."
        )

    issues: list[str] = []
    uf_code = key[0:2]
    uf = uf_by_code(int(uf_code))
    if uf is None:
        issues.append(f"Unknown UF code {uf_code}.")

    yy, mm = key[2:4], key[4:6]
    if not 1 <= int(mm) <= 12:  # noqa: PLR2004
        issues.append(f"Invalid month {mm} in AAMM.")

    document = key[6:20]
    cnpj = validate_cnpj(document)
    doc_type: Literal["CNPJ", "CPF", "unknown"] = "unknown"
    doc_valid = False
    if cnpj.valid:
        doc_type, doc_valid = "CNPJ", True
    elif document.startswith("000") and validate_cpf(document[3:]).valid:
        doc_type, doc_valid, document = "CPF", True, document[3:]
    else:
        issues.append("Emitter document is neither a valid CNPJ nor a zero-padded valid CPF.")

    model = key[20:22]
    if model not in MODELS:
        issues.append(f"Unknown model {model}; expected 55 (NF-e) or 65 (NFC-e).")
    emission_type = key[34]
    if emission_type not in EMISSION_TYPES:
        issues.append(f"Unknown emission type {emission_type}.")

    check_digit = int(key[43])
    expected = access_key_check_digit(key[:43])
    if check_digit != expected:
        issues.append(f"Check digit mismatch: expected {expected}, got {check_digit}.")

    return AccessKeyInfo(
        access_key=key,
        valid=not issues,
        issues=issues,
        uf_code=uf_code,
        uf=uf.abbreviation if uf else None,
        year_month=f"20{yy}-{mm}",
        emitter_document=document,
        emitter_document_type=doc_type,
        emitter_document_valid=doc_valid,
        model=model,
        model_description=MODELS.get(model),
        series=int(key[22:25]),
        number=int(key[25:34]),
        emission_type=emission_type,
        emission_type_description=EMISSION_TYPES.get(emission_type),
        numeric_code=key[35:43],
        check_digit=check_digit,
        expected_check_digit=expected,
    )
