from __future__ import annotations

import pytest

from br_tax_mcp.domain.documents import (
    cnpj_check_digits,
    cpf_check_digits,
    validate_cnpj,
    validate_cpf,
)


@pytest.mark.parametrize("cnpj", ["11.222.333/0001-81", "11222333000181", " 11222333000181 "])
def test_valid_numeric_cnpj(cnpj: str) -> None:
    result = validate_cnpj(cnpj)
    assert result.valid
    assert result.normalized == "11222333000181"
    assert result.formatted == "11.222.333/0001-81"
    assert not result.alphanumeric


def test_alphanumeric_cnpj_matches_published_example() -> None:
    # Example published by Receita Federal for the alphanumeric CNPJ (IN RFB 2.229/2024).
    assert cnpj_check_digits("12ABC34501DE") == "35"
    result = validate_cnpj("12.abc.345/01de-35")
    assert result.valid
    assert result.alphanumeric
    assert result.formatted == "12.ABC.345/01DE-35"


def test_alphanumeric_algorithm_reduces_to_numeric_algorithm() -> None:
    assert cnpj_check_digits("112223330001") == "81"


@pytest.mark.parametrize(
    ("cnpj", "fragment"),
    [
        ("11.222.333/0001-82", "expected 81"),
        ("1122233300018", "14 characters"),
        ("00000000000000", "repeated"),
        ("12ABC34501DEAB", "must be digits"),
        ("12AB#34501DE35", "must be digits"),
    ],
)
def test_invalid_cnpj_reports_reason(cnpj: str, fragment: str) -> None:
    result = validate_cnpj(cnpj)
    assert not result.valid
    assert result.formatted is None
    assert result.reason is not None
    assert fragment in result.reason


def test_valid_cpf() -> None:
    assert cpf_check_digits("529982247") == "25"
    result = validate_cpf("529.982.247-25")
    assert result.valid
    assert result.formatted == "529.982.247-25"


@pytest.mark.parametrize(
    ("cpf", "fragment"),
    [("529.982.247-24", "expected 25"), ("111.111.111-11", "repeated"), ("1234", "11 digits")],
)
def test_invalid_cpf(cpf: str, fragment: str) -> None:
    result = validate_cpf(cpf)
    assert not result.valid
    assert result.reason is not None
    assert fragment in result.reason
