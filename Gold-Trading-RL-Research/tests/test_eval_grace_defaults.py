"""Regression guard: eval.py must not default to the rejected grace config.

AGENTS.md records `64/0.10/0.25/0.50` as REJECTED (it failed Run113H val) and
`64/0.25/0.25/0.50` as the approved frozen configuration. eval.py used to
default `min-pnl-to-target` to 0.10, so anyone passing only
`--management-long-max-hold-grace` silently reproduced the rejected setup.
"""
from __future__ import annotations

import inspect
from pathlib import Path

from gold_rl import eval as ev

# Public copy: eval.py now lives in the gold_rl package.
ROOT = Path(ev.__file__).resolve().parent
APPROVED_MIN_PNL = 0.25
APPROVED_MIN_MFE = 0.25
APPROVED_MIN_RETAINED = 0.50
REJECTED_MIN_PNL = 0.10

GRACE_FUNCS = (
    ev.build_env,
    ev.resolve_multi_start_indices,
    ev.evaluate_checkpoint,
)


def test_cli_default_is_the_approved_value() -> None:
    parser = ev.parse_args.__wrapped__() if hasattr(ev.parse_args, "__wrapped__") else None
    assert parser is None  # parse_args builds and parses; inspect the source instead
    source = (ROOT / "eval.py").read_text(encoding="utf-8")
    marker = '"--management-long-max-hold-grace-min-pnl-to-target",'
    index = source.index(marker)
    block = source[index : index + 400]
    assert "default=0.25," in block, "CLI default must be the approved 0.25"
    assert "default=0.10," not in block, "CLI default must not be the rejected 0.10"


def test_function_defaults_are_the_approved_values() -> None:
    for func in GRACE_FUNCS:
        params = inspect.signature(func).parameters
        pnl = params["management_long_max_hold_grace_min_pnl_to_target"].default
        mfe = params["management_long_max_hold_grace_min_mfe_to_target"].default
        retained = params["management_long_max_hold_grace_min_retained_mfe"].default
        assert pnl == APPROVED_MIN_PNL, f"{func.__name__}: min_pnl {pnl} != {APPROVED_MIN_PNL}"
        assert pnl != REJECTED_MIN_PNL, f"{func.__name__} still defaults to the rejected 0.10"
        assert mfe == APPROVED_MIN_MFE, f"{func.__name__}: min_mfe {mfe}"
        assert retained == APPROVED_MIN_RETAINED, f"{func.__name__}: retained {retained}"


def test_no_source_line_still_defaults_min_pnl_to_the_rejected_value() -> None:
    source = (ROOT / "eval.py").read_text(encoding="utf-8")
    offending = [
        line.strip()
        for line in source.splitlines()
        if "management_long_max_hold_grace_min_pnl_to_target" in line and "0.10" in line
    ]
    assert not offending, offending


# Public copy: test_agents_md_documents_the_rejection removed (it read an internal
# working-notes file that is not published).
