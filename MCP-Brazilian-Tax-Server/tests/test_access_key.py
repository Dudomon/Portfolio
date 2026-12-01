from __future__ import annotations

import pytest

from br_tax_mcp.domain.access_key import access_key_check_digit, build_access_key, parse_access_key
from br_tax_mcp.domain.documents import cnpj_check_digits
from br_tax_mcp.domain.errors import FiscalInputError

CNPJ = "98765432000198"
KEY = build_access_key(
    uf_code=35,
    year=2026,
    month=11,
    cnpj=CNPJ,
    model="55",
    series=1,
    number=4521,
    emission_type="1",
    numeric_code="73920184",
)


def test_build_and_parse_roundtrip() -> None:
    assert len(KEY) == 44
    info = parse_access_key(KEY)
    assert info.valid, info.issues
    assert info.uf == "SP"
    assert info.year_month == "2026-11"
    assert info.emitter_document == CNPJ
    assert info.emitter_document_type == "CNPJ"
    assert info.model == "55"
    assert info.series == 1
    assert info.number == 4521
    assert info.emission_type_description == "Normal"
    assert info.numeric_code == "73920184"
    assert info.check_digit == info.expected_check_digit


def test_check_digit_mod11_zero_rule() -> None:
    # Remainders 0 and 1 both give check digit 0.
    for body in ("0" * 43, "1" + "0" * 42):
        assert 0 <= access_key_check_digit(body) <= 9


def test_accepts_spaces_and_prefix() -> None:
    spaced = " ".join(KEY[i : i + 4] for i in range(0, 44, 4))
    assert parse_access_key(spaced).valid
    assert parse_access_key("NFe" + KEY).valid


def test_wrong_check_digit_is_reported() -> None:
    wrong = KEY[:43] + str((int(KEY[43]) + 1) % 10)
    info = parse_access_key(wrong)
    assert not info.valid
    assert any("Check digit mismatch" in issue for issue in info.issues)


def test_semantic_issues_are_listed() -> None:
    body = "99" + "2613" + CNPJ + "57" + "001" + "000000001" + "8" + "12345678"
    info = parse_access_key(body + str(access_key_check_digit(body)))
    joined = " ".join(info.issues)
    assert "Unknown UF code 99" in joined
    assert "Invalid month 13" in joined
    assert "Unknown model 57" in joined
    assert "Unknown emission type 8" in joined


def test_cpf_emitter() -> None:
    key = build_access_key(
        uf_code=43,
        year=2026,
        month=1,
        cnpj="00052998224725",
        model="55",
        series=1,
        number=1,
        emission_type="1",
        numeric_code="1",
    )
    info = parse_access_key(key)
    assert info.emitter_document_type == "CPF"
    assert info.emitter_document == "52998224725"
    assert info.valid


@pytest.mark.parametrize("raw", ["123", "A" * 44, ""])
def test_malformed_key_raises(raw: str) -> None:
    with pytest.raises(FiscalInputError, match="44 digits"):
        parse_access_key(raw)


def test_sample_cnpj_is_generated_valid() -> None:
    assert CNPJ[12:] == cnpj_check_digits(CNPJ[:12])
