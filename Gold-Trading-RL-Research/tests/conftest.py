"""Shared offline fixtures for the public copy (added; not in the original tests).

Several transformer tests build bundles without passing explicit M5/M15 oracle
inputs, so ``build_bundle`` falls back to ``data/gold_m5.csv`` and
``data/gold_m15.csv`` relative to the working directory. In the private
repository those were real broker exports. Here they are replaced by SYNTHETIC
random-walk files (``gold_rl.synthetic``) written to a temporary directory, and
only the transformer tests run from that directory.
"""
from __future__ import annotations

import pytest

from gold_rl.synthetic import write_oracle_csvs

# Covers the synthetic M1 test bundles, which start at epoch 1_700_000_000.
SYNTHETIC_ORACLE_START = 1_699_000_000
SYNTHETIC_ORACLE_END = 1_702_000_000


@pytest.fixture(scope="session")
def synthetic_oracle_workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_oracle_inputs")
    write_oracle_csvs(root / "data", SYNTHETIC_ORACLE_START, SYNTHETIC_ORACLE_END)
    return root


@pytest.fixture(autouse=True)
def _transformer_tests_use_synthetic_oracle_inputs(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] == "test_transformer":
        monkeypatch.chdir(request.getfixturevalue("synthetic_oracle_workdir"))
    yield
