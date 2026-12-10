"""Synthetic, CPU-only validation of the long offer benchmark. No real outcomes, MT5 or torch."""
import ast
import calendar
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import long_offer_benchmark as probe

SOURCE = Path(probe.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)
FUNCTIONS = {n.name: n for n in ast.walk(TREE) if isinstance(n, ast.FunctionDef)}
START = calendar.timegm((2020, 1, 6, 0, 0, 0))          # a Monday


def synthetic(n=20000, seed=3):
    """Weekday M5 bars (weekends skipped) with a random walk; all rows valid."""
    stamps, t = [], START
    while len(stamps) < n:
        if (t // 86400 + 3) % 7 < 5:                      # 1970-01-01 was a Thursday
            stamps.append(t)
        t += 300
    stamps = np.asarray(stamps, dtype=np.int64)
    rng = np.random.default_rng(seed)
    close = 1500 + np.cumsum(rng.normal(0, 0.6, n))
    open_ = np.concatenate(([close[0]], close[:-1])) + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + rng.exponential(0.3, n)
    low = np.minimum(open_, close) - rng.exponential(0.3, n)
    atr = np.abs(rng.normal(1.0, 0.3, n)) + 0.2
    return {"time_real": stamps, "open": open_.astype(np.float32),
            "high": high.astype(np.float32), "low": low.astype(np.float32),
            "close": close.astype(np.float32), "atr14_points": atr.astype(np.float32),
            "valid_mask": np.ones(n, dtype=np.int8)}


@pytest.fixture(scope="module")
def data():
    return synthetic()


# ------------------------------------------------------------------ outcome engine
def flat(n=20, level=100.0):
    return {k: np.full(n, level) for k in ("open", "high", "low", "close")}


def test_first_touch_stop_first_target_horizon_and_cost():
    p = flat()
    p["low"][3] = 90.0                                    # stop and target on the same bar
    p["high"][3] = 200.0
    r = probe.first_touch([1], p["open"], p["high"], p["low"], p["close"], 5.0, 10.0, horizon=5)
    assert r[0] == pytest.approx((-5.0 - 0.2) / 5.0)
    p = flat()
    p["high"][4] = 111.0                                  # target only (entry 100 + 10)
    p["low"][5] = 50.0                                    # later stop is irrelevant
    r = probe.first_touch([1], p["open"], p["high"], p["low"], p["close"], 5.0, 10.0, horizon=5)
    assert r[0] == pytest.approx((10.0 - 0.2) / 5.0)
    p = flat()
    p["close"][6] = 103.0                                 # horizon close of bar i+5
    r = probe.first_touch([1], p["open"], p["high"], p["low"], p["close"], 5.0, 10.0, horizon=5)
    assert r[0] == pytest.approx((3.0 - 0.2) / 5.0)
    p = flat()
    p["open"][2] = 101.0                                  # entry is open[i+1]
    p["low"][2] = 96.0                                    # bar i+1 itself counts: 101-5=96
    r = probe.first_touch([1], p["open"], p["high"], p["low"], p["close"], 5.0, 10.0, horizon=5)
    assert r[0] == pytest.approx(-1.04)
    p = flat()
    p["low"][1] = 0.0                                     # bar i itself is not in the horizon
    r = probe.first_touch([1], p["open"], p["high"], p["low"], p["close"], 5.0, 10.0, horizon=5)
    assert r[0] == pytest.approx(-0.04)
    assert probe.COST == 0.20 and probe.HORIZON == 288


def test_atr_geometry_uses_atr_of_signal_bar():
    p = flat(300)
    p["atr14_points"] = np.full(300, 2.0)
    p["atr14_points"][1] = 4.0
    p["high"][3] = 100 + 9.1875 * 4.0
    table = probe.outcome_table(np.array([1]), p)
    assert table["R_atr"][0] == pytest.approx((9.1875 * 4.0 - 0.2) / (3.5 * 4.0))
    assert table["R_fixed"][0] == pytest.approx(-0.2 / 16.0)          # horizon close == entry


def test_eligibility_drops_horizon_crossing_split_end_and_invalid_bars():
    valid = np.ones(30, dtype=np.int8)
    atr = np.ones(30)
    idx = probe.eligible_bars(valid, atr, 0, 20, horizon=5)
    assert idx.tolist() == list(range(0, 15))               # i + 5 <= 19
    valid[7] = 0
    atr[3] = np.nan
    atr[10] = 0.0
    idx = probe.eligible_bars(valid, atr, 2, 20, horizon=5)
    assert 3 not in idx and 6 not in idx and 7 not in idx and 10 not in idx
    assert idx.min() == 2 and idx.max() == 14
    assert probe.eligible_bars(valid, atr, 18, 20, horizon=5).size == 0


# ------------------------------------------------------------------ signal mechanics
def test_edge_trigger_and_thinning():
    cond = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert np.flatnonzero(probe.edge(cond)).tolist() == [1, 4, 9]
    sig = np.zeros(60, dtype=bool)
    sig[[0, 5, 11, 12, 23, 24, 40]] = True
    assert np.flatnonzero(probe.thin(sig)).tolist() == [0, 12, 24, 40]
    assert probe.THIN_BARS == 12


def test_htf_incomplete_bucket_is_never_used(data):
    b = probe.htf(data, "H4")
    stamps = data["time_real"]
    j = int(np.flatnonzero((stamps % 14400) == 7200)[3])   # middle of an H4 bucket
    assert b["completed"][j] == b["completed"][j - 1]
    own = stamps[j] // 14400
    # last completed bucket at j is strictly earlier than bar j's own bucket
    starts = np.flatnonzero(np.r_[True, (stamps[1:] // 14400) != (stamps[:-1] // 14400)])
    assert stamps[starts[b["completed"][j] - 1]] // 14400 < own
    poisoned = {k: v.copy() for k, v in data.items()}
    same_bucket = np.flatnonzero(stamps // 14400 == own)
    poisoned["high"][same_bucket] = 1e6
    poisoned["close"][same_bucket] = 1e6
    pb = probe.htf(poisoned, "H4")
    for series in ("high", "close"):
        a = probe.at_last_completed(b[series], b["completed"])
        c = probe.at_last_completed(pb[series], pb["completed"])
        assert a[j] == c[j]
    last_bar = same_bucket[-1]                              # closes at the bucket end by the clock
    assert stamps[last_bar] + 300 == (own + 1) * 14400
    assert pb["completed"][last_bar] == b["completed"][j] + 1
    assert probe.at_last_completed(pb["high"], pb["completed"])[last_bar] == 1e6


def test_every_rule_is_causal(data):
    rules = probe.rule_list()
    base = probe.signals(rules, data)
    fams = {r["family"] for r in rules if base[r["id"]].any()}
    assert fams == {"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"}
    n = len(data["close"])
    rng = np.random.default_rng(11)
    for j in (6500, 13001):
        poisoned = {k: v.copy() for k, v in data.items()}
        for key in ("open", "high", "low", "close", "atr14_points"):
            poisoned[key][j + 1:] = rng.normal(poisoned[key][j], 50, n - j - 1).astype(np.float32)
        poisoned["valid_mask"][j + 1:] = rng.integers(0, 2, n - j - 1)
        other = probe.signals(rules, poisoned)
        prefix = probe.signals(rules, {k: v[:j + 1] for k, v in data.items()})
        for r in rules:
            assert np.array_equal(base[r["id"]][:j + 1], other[r["id"]][:j + 1]), r["id"]
            assert np.array_equal(base[r["id"]][:j + 1], prefix[r["id"]]), r["id"]


def test_rule_list_is_the_predeclared_grid():
    rules = probe.rule_list()
    counts = {}
    for r in rules:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
    assert counts == {"F1": 11, "F2": 8, "F3": 8, "F4": 8, "F5": 8, "F6": 3, "F7": 24, "F8": 4}
    assert len(rules) == 74 == probe.build_spec()["gate_candidate_rules"]
    assert len({r["id"] for r in rules}) == 74
    assert "F1_H4_N20" in {r["id"] for r in rules}


def test_clock_and_session_rules_fire_once_per_day(data):
    rules = {r["id"]: r for r in probe.rule_list()}
    sig = probe.signals([rules["F7_H10"], rules["F5_S1630_R30_W120"], rules["F8_UP"]], data)
    stamps = data["time_real"]
    days = stamps // 86400
    f7 = np.flatnonzero(sig["F7_H10"])
    assert np.all(stamps[f7] % 86400 == 36000) and len(np.unique(days[f7])) == len(f7)
    f5 = np.flatnonzero(sig["F5_S1630_R30_W120"])
    tod = stamps[f5] % 86400
    assert np.all((tod >= 59400 + 1800) & (tod < 59400 + 1800 + 7200))
    assert len(np.unique(days[f5])) == len(f5)
    f8 = np.flatnonzero(sig["F8_UP"])
    assert np.all(np.isin(f8, np.unique(days, return_index=True)[1]))


# ------------------------------------------------------------------ matched control
def test_matched_control_arithmetic_hand_example():
    # one year, cells: hour 10 tercile 0 (R 1, 3), hour 11 tercile 0 (R 10), others
    stamps = np.array([START + 10 * 3600, START + 10 * 3600 + 86400, START + 11 * 3600,
                       START + 12 * 3600, START + 13 * 3600, START + 14 * 3600])
    atr = np.array([1.0, 1.0, 1.0, 5.0, 9.0, 9.0])
    R = np.array([1.0, 3.0, 10.0, 0.0, 4.0, 8.0])
    ctrl = probe.control_arrays(stamps, atr, R, R)
    assert ctrl["terc"].tolist() == [0, 0, 0, 1, 2, 2]
    positions = np.array([0, 2])                                       # signals at R=1 and R=10
    stats = probe.rule_stats(positions, ctrl, R, R, hour_cells=True, years=[2020], min_signals=1)
    base = 0.5 * 2.0 + 0.5 * 10.0                                      # shares x cell means
    assert stats["by_year"]["2020"]["excess_fixed"] == pytest.approx((1 + 10) / 2 - base)
    # F7 rule: tercile-only cells; tercile 0 mean = (1+3+10)/3
    stats7 = probe.rule_stats(positions, ctrl, R, R, hour_cells=False, years=[2020], min_signals=1)
    assert stats7["by_year"]["2020"]["excess_fixed"] == pytest.approx(5.5 - 14 / 3)
    assert stats7["S_fixed"] == pytest.approx(5.5 - 14 / 3)


def test_eligibility_threshold_and_equal_weight_mean():
    years = np.repeat([2018, 2019, 2020], 100)
    d = np.concatenate([np.full(100, 0.1), np.full(100, -0.3), np.full(100, 0.5)])
    ctrl = {"year": years, "d_fixed_h": d, "d_atr_h": d * 2, "d_fixed_t": d, "d_atr_t": d}
    pos = np.concatenate([np.arange(0, 30), np.arange(100, 129), np.arange(200, 260)])
    stats = probe.rule_stats(pos, ctrl, d, d, True, years=[2018, 2019, 2020])
    assert stats["eligible_year_list"] == [2018, 2020]                 # 29 signals in 2019
    assert stats["S_fixed"] == pytest.approx((0.1 + 0.5) / 2)          # equal weight, not pooled
    assert stats["S_atr"] == pytest.approx(0.6)
    assert stats["years_positive"] == 2 and stats["signals_per_eligible_year"] == 45
    assert probe.MIN_SIGNALS_PER_YEAR == 30


# ------------------------------------------------------------------ placebo and p-values
def test_placebo_offsets_rotation_and_common_shift():
    offsets = probe.placebo_offsets(10000)
    assert np.array_equal(offsets, probe.placebo_offsets(10000))
    assert len(offsets) == 1000 and offsets.min() >= 2016 and offsets.max() <= 10000 - 2016
    assert not np.array_equal(offsets, probe.placebo_offsets(10000, seed=1))
    p = np.array([0, 5, 9998, 9999])
    assert probe.rotate(p, 3, 10000).tolist() == [3, 8, 1, 2]
    assert sorted(probe.rotate(np.arange(10000), 4321, 10000)) == list(range(10000))
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(2014, 2027), 400)
    n = len(years)
    ctrl = {"year": years, "d_fixed_h": rng.normal(0, 1, n), "d_fixed_t": rng.normal(0, 1, n),
            "d_atr_h": np.zeros(n), "d_atr_t": np.zeros(n)}
    rules = {"a": np.sort(rng.choice(n, 800, replace=False)),
             "b": np.sort(rng.choice(n, 900, replace=False)),
             "c": np.arange(10)}                                       # too few years: -inf
    hour = {"a": True, "b": False, "c": True}
    offs = np.array([2100, 3000])
    maxima = probe.placebo_max(rules, hour, ctrl, offs)
    for t, o in enumerate(offs):                                       # brute force, own T
        expect = []
        for rid, pos in rules.items():
            d = ctrl["d_fixed_h"] if hour[rid] else ctrl["d_fixed_t"]
            q = [(int(x) + int(o)) % n for x in pos]                   # same offset for all
            per_year = []
            for y in range(2014, 2027):
                vals = [d[x] for x in q if years[x] == y]
                if len(vals) >= 30:
                    per_year.append(np.mean(vals))
            k = len(per_year)
            sd = np.std(per_year, ddof=1) if k > 1 else 0.0
            expect.append(np.mean(per_year) / (sd / np.sqrt(k)) if k >= 11 and sd > 0
                          else -np.inf)
        assert maxima[t] == pytest.approx(max(expect))
        assert np.isfinite(maxima[t])
    only_c = probe.placebo_max({"c": rules["c"]}, hour, ctrl, offs)
    assert np.all(only_c == -np.inf)                                   # k < 11 -> -inf
    assert np.all(probe.placebo_max({}, hour, ctrl, offs) == -np.inf)


def test_t_statistic_hand_example_and_undefined_cases():
    values = [0.1, 0.2, 0.3, 0.0, 0.1, 0.2, 0.3, 0.0, 0.1, 0.2, 0.3]
    m, sd = np.mean(values), np.std(values, ddof=1)
    assert probe.t_stat(values) == pytest.approx(m / (sd / np.sqrt(11)))
    assert probe.t_stat([0.1] * 11) is None                            # zero std
    assert probe.t_stat(values[:10]) is None                           # k < 11
    years = np.repeat(np.arange(2014, 2027), 100)
    d = np.tile(np.r_[np.full(50, 0.2), np.full(50, -0.1)], 13)
    ctrl = {"year": years, "d_fixed_h": d, "d_atr_h": d, "d_fixed_t": d, "d_atr_t": d}
    st = probe.rule_stats(np.arange(len(years)), ctrl, d, d, True)
    assert st["eligible_years"] == 13 and st["T_fixed"] is None        # identical years
    assert st["S_fixed"] == pytest.approx(0.05)
    flat_max = probe.placebo_max({"x": np.arange(len(years))}, {"x": True}, ctrl,
                                 np.array([100, 650]))
    assert np.all(flat_max == -np.inf)                                 # zero std in the draw


def test_family_membership_uses_counts_only():
    row = {"eligible_years": 11, "signals_per_eligible_year": 50.0}
    assert probe.in_family(row)
    assert not probe.in_family({**row, "eligible_years": 10})
    assert not probe.in_family({**row, "signals_per_eligible_year": 49.9})
    node = FUNCTIONS["in_family"]
    keys = {n.value for stmt in node.body[1:] for n in ast.walk(stmt)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert keys == {"eligible_years", "signals_per_eligible_year"}
    body = ast.unparse(FUNCTIONS["dev_stage"])
    assert "in_family(stats[rid])" in body
    assert body.index("family = ") < body.index("placebo_max(")
    assert "if rid in family else None" in body


def test_rule_outside_family_fails_g3():
    rules = [{"id": "F7_a", "family": "F7"}]
    s = {"S_fixed": 0.2, "S_atr": 0.2, "eligible_years": 12, "years_positive": 12,
         "signals_per_eligible_year": 40.0, "T_fixed": 9.0}
    assert not probe.in_family(s)
    s["p_fw"] = None                                                   # what dev_stage assigns
    d = probe.decide(rules, {"F7_a": s})
    assert not d["gates"]["F7_a"]["G3_familywise"] and d["verdict"] == "NO_OFFER_BEATS_RANDOM"


def test_familywise_p_formula():
    maxima = np.array([0.01, 0.02, 0.05, 0.10])
    assert probe.familywise_p(0.05, maxima) == pytest.approx((1 + 2) / 5)
    assert probe.familywise_p(0.2, maxima) == pytest.approx(1 / 5)
    assert probe.familywise_p(None, maxima) is None
    assert probe.familywise_p(0.0, np.array([-np.inf, -np.inf])) == pytest.approx(1 / 3)


# ------------------------------------------------------------------ gates
def stat(S=0.1, Sa=0.1, years=12, pos=11, per_year=60, p=0.01):
    return {"S_fixed": S, "S_atr": Sa, "eligible_years": years, "years_positive": pos,
            "signals_per_eligible_year": per_year, "p_fw": p}


def test_gate_logic_including_neighbour():
    rules = [{"id": "F1_a", "family": "F1"}, {"id": "F1_b", "family": "F1"},
             {"id": "F7_a", "family": "F7"}]
    stats = {"F1_a": stat(), "F1_b": stat(S=0.01, pos=8), "F7_a": stat()}
    d = probe.decide(rules, stats)
    assert d["passing"] == ["F1_a", "F7_a"]                  # F1_b fails G2 only
    assert "G6_neighbour" not in d["gates"]["F7_a"] and d["verdict"] == "OFFER_BEATS_RANDOM"
    stats["F1_b"] = stat(S=0.2, pos=7)                       # neighbour fails years >= 8
    d = probe.decide(rules, stats)
    assert not d["gates"]["F1_a"]["G6_neighbour"] and "F1_a" not in d["passing"]
    assert d["gates"]["F1_b"]["G6_neighbour"]
    for change, gate in ((dict(years=10), "G1_years"), (dict(pos=9), "G1_years"),
                         (dict(S=0.049), "G2_size"), (dict(p=0.051), "G3_familywise"),
                         (dict(p=None), "G3_familywise"), (dict(per_year=49.9), "G4_activity"),
                         (dict(Sa=0.0), "G5_atr_agrees")):
        stats = {"F1_a": stat(**change), "F1_b": stat(), "F7_a": stat(S=None, Sa=None, p=None)}
        d = probe.decide(rules, stats)
        assert not d["gates"]["F1_a"][gate]
        assert "F1_a" not in d["passing"]
    stats = {k: stat(S=0.01) for k in ("F1_a", "F1_b", "F7_a")}
    assert probe.decide(rules, stats)["verdict"] == "NO_OFFER_BEATS_RANDOM"


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [0.1, -0.2, 0.3, 0.05, 0.0, 0.12]
    ci = probe.bootstrap_ci(values)
    assert ci == probe.bootstrap_ci(values) and ci[0] <= np.mean(values) <= ci[1]
    assert probe.bootstrap_ci([]) is None


# ------------------------------------------------------------------ teacher mapping
def test_ledger_signal_bars_exact_timestamp_match():
    stamps = np.array([100, 400, 700, 1000])
    ledger = {"entries": [{"time_real": 700, "side": 1}, {"time_real": 1000, "side": 1}]}
    assert probe.ledger_signal_bars(ledger, stamps).tolist() == [1, 2]
    with pytest.raises(RuntimeError, match="exact"):
        probe.ledger_signal_bars({"entries": [{"time_real": 701, "side": 1}]}, stamps)
    with pytest.raises(RuntimeError, match="non-LONG"):
        probe.ledger_signal_bars({"entries": [{"time_real": 700, "side": -1}]}, stamps)


# ------------------------------------------------------------------ plan, verify, run
def test_spec_is_deterministic_and_complete():
    a, b = probe.build_spec(), probe.build_spec()
    assert probe.canonical_hash(a) == probe.canonical_hash(b)
    assert a["gates"] == probe.GATES and len(a["gates"]) == 6
    assert (a["placebo"]["draws"], a["placebo"]["seed"], a["placebo"]["margin"]) ==         (1000, probe.PLACEBO_SEED, 2016)
    assert "max-T" in a["gates"][2] and "counts only" in a["gates"][2]
    assert a["bootstrap"]["draws"] == 10000
    assert a["data"]["dev"]["end_index_exclusive"] == 846718
    assert a["confirm"] == "RUN_LONG_OFFER_BENCHMARK_20261114"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    for name in probe.OWN:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((probe.ROOT / name).read_bytes())
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "OUT", tmp_path / "analysis" / probe.STUDY)
    monkeypatch.setattr(probe, "PLAN", tmp_path / "run_versions" / "plan.json")
    monkeypatch.setattr(probe, "RESULTS_PLAN", tmp_path / "run_versions" / "results.json")
    monkeypatch.setattr(probe, "RESULTS_DOC", tmp_path / "docs" / "results.md")
    monkeypatch.setattr(probe, "input_files", lambda: [])
    monkeypatch.setattr(probe, "data_facts", lambda: {"reference": {}})
    return tmp_path


def test_prepare_verify_and_tamper(sandbox):
    plan = probe.prepare()
    assert probe.verify()["spec_sha256"] == plan["spec_sha256"]
    probe.prepare()                                             # identical plan: no-op
    (sandbox / probe.OWN[0]).write_text("# changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="mismatch"):
        probe.verify()
    with pytest.raises(RuntimeError, match="divergent"):
        probe.prepare()


# Public copy: test_run_refuses_without_confirm_or_committed_plan removed; it ran
# `git init/add/commit` in a temporary sandbox to exercise the commit-sealing guard.


def test_run_end_to_end_on_synthetic_bundle(sandbox, monkeypatch, data):
    n = len(data["close"])
    stamps = data["time_real"]
    dev_end = 15000
    later_a = tuple(__import__("time").gmtime(int(stamps[15500]))[:3])
    later_b = tuple(__import__("time").gmtime(int(stamps[-1]))[:3])
    monkeypatch.setattr(probe, "DEV_END", dev_end)
    monkeypatch.setattr(probe, "LATER_WINDOWS", [(later_a, later_b)])
    monkeypatch.setattr(probe, "load_prices",
                        lambda stop=None: {k: v[:stop].copy() if stop else v.copy()
                                           for k, v in data.items()})
    probe.prepare()
    monkeypatch.setattr(probe, "verify", lambda require_git=False: probe.read_json(probe.PLAN))
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **k: "commit")
    results = probe.run(probe.CONFIRM)
    assert results["dev"]["verdict"] == "NO_OFFER_BEATS_RANDOM"     # one year < 11 years
    assert (probe.OUT / "VERDICT.json").exists() and (probe.OUT / "outcomes_dev.npz").exists()
    assert probe.read_json(probe.RESULTS_PLAN)["verdict"] == results["dev"]["verdict"]
    assert "Veredito" in probe.RESULTS_DOC.read_text(encoding="utf-8")
    assert "consumed" in results["later"]["label"]
    assert results["dev"]["eligible_bars"] < dev_end and n > dev_end
    with pytest.raises(RuntimeError, match="already exist"):
        probe.run(probe.CONFIRM)


# ------------------------------------------------------------------ static guards
def test_no_forbidden_imports_and_import_is_light():
    imported = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert not imported & {"MetaTrader5", "torch", "revival", "eval", "regime_exposure_probe",
                           "run137_teacher_probe", "train_recurrent_ppo_v1", "requests", "socket"}
    out = subprocess.check_output(
        [sys.executable, "-B", "-c", "import sys, long_offer_benchmark; "
         "print(sorted(m for m in ('torch','MetaTrader5','revival','eval') if m in sys.modules))"],
        cwd=probe.ROOT, text=True)
    assert out.strip() == "[]"


def called_names(fn):
    node = FUNCTIONS[fn]
    names = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                names.add(n.func.id)
            elif isinstance(n.func, ast.Attribute):
                names.add(n.func.attr)
        elif isinstance(n, ast.Name):
            names.add(n.id)
    return names & set(FUNCTIONS)


def closure(roots):
    seen, todo = set(), list(roots)
    while todo:
        fn = todo.pop()
        if fn in seen:
            continue
        seen.add(fn)
        todo.extend(called_names(fn) - seen)
    return seen


def test_prepare_verify_plan_never_reach_the_outcome_engine():
    reach = closure(["prepare", "verify", "show_plan", "build_plan", "data_facts"])
    assert not reach & {"first_touch", "outcome_table", "cached_outcomes", "load_prices",
                        "dev_stage", "later_stage", "run", "signals"}
    assert "first_touch" in closure(["run"])
    body = ast.unparse(FUNCTIONS["run"])
    assert body.index("VERDICT.json") < body.index("later_stage(")      # verdict written first
    assert {fn for fn in FUNCTIONS if "load_prices" in called_names(fn)} == \
        {"dev_stage", "later_stage"}
    assert "DEV_END" in ast.unparse(FUNCTIONS["dev_stage"]).split("load_prices(")[1][:20]


WRITERS = {"write_json_new", "write_text_new", "write_npz_new"}


def test_writes_only_through_guarded_helpers(sandbox):
    mutating = {"write_text", "write_bytes", "savez", "savez_compressed", "save", "unlink",
                "rename", "replace", "rmtree", "mkdir", "touch"}
    for name, fn in FUNCTIONS.items():
        for n in ast.walk(fn):
            if not isinstance(n, ast.Call):
                continue
            attr = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
            if attr in mutating and not (attr == "replace" and isinstance(n.func.value, ast.Call)):
                assert name in WRITERS, (name, attr)
            if attr == "open":
                modes = [a.value for a in n.args if isinstance(a, ast.Constant)]
                modes += [k.value.value for k in n.keywords if k.arg == "mode"]
                if any(set(str(m)) & set("wxa+") for m in modes):
                    assert name in WRITERS, (name, modes)
        for writer in WRITERS:
            if name not in WRITERS and writer in called_names(name):
                pass
    with pytest.raises(RuntimeError, match="outside"):
        probe.write_json_new(sandbox / "elsewhere.json", {})
    with pytest.raises(RuntimeError, match="outside"):
        probe.write_text_new(probe.ROOT / "docs" / "other.md", "x")
    probe.write_json_new(probe.OUT / "x.json", {"a": 1})
    with pytest.raises(FileExistsError):
        probe.write_json_new(probe.OUT / "x.json", {"a": 1})
