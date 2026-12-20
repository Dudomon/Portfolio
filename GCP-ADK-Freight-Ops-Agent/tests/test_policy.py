from datetime import date

import pytest

from freight_ops.policy import DEFAULT_POLICY, decide_quote, validate_tender
from freight_ops.schemas import LaneStats, LoadTender

TODAY = date(2026, 6, 1)


def stats(loads=20, p25=2500.0, median=2700.0, p75=2900.0):
    return LaneStats(origin_state="TX", destination_state="GA", equipment="dry van", loads=loads,
                     p25_usd=p25, median_usd=median, p75_usd=p75, window_days=90)


def test_clean_tender_is_quoted_automatically(tender):
    d = decide_quote(LoadTender(**tender), stats(), None)
    assert d.suggested_rate_usd == 2700
    assert d.floor_usd == pytest.approx(2250) and d.ceiling_usd == pytest.approx(3190)
    assert not d.needs_human_approval and d.reasons == []


@pytest.mark.parametrize("rate,reason", [(2000, "below the lane floor"), (3500, "above the lane ceiling")])
def test_rates_outside_band_need_approval(tender, rate, reason):
    d = decide_quote(LoadTender(**tender), stats(), rate)
    assert d.needs_human_approval and any(reason in r for r in d.reasons)


def test_hazmat_adds_premium_and_requires_approval(tender):
    d = decide_quote(LoadTender(**{**tender, "hazmat": True}), stats(), None)
    assert d.suggested_rate_usd == round(2700 * 1.15, -1)
    assert d.needs_human_approval and "hazmat load" in d.reasons


def test_thin_history_never_auto_prices(tender):
    d = decide_quote(LoadTender(**tender), stats(loads=2), None)
    assert d.suggested_rate_usd is None and d.needs_human_approval


def test_large_quote_needs_sign_off(tender):
    d = decide_quote(LoadTender(**tender), stats(p25=6000, median=6500, p75=7000), None)
    assert any("automatic quote limit" in r for r in d.reasons)


def test_overweight_flagged(tender):
    d = decide_quote(LoadTender(**{**tender, "weight_lbs": DEFAULT_POLICY.max_weight_lbs + 1}), stats(), None)
    assert d.needs_human_approval


@pytest.mark.parametrize("change,problem", [
    ({"pickup_date": "2026-05-01"}, "in the past"),
    ({"delivery_date": "2026-06-02", "pickup_date": "2026-06-04"}, "before pickup"),
    ({"equipment": "reefer"}, "without a temperature"),
    ({"temperature_f": 34}, "non-refrigerated"),
    ({"weight_lbs": 0}, "positive"),
])
def test_validation_rules(tender, change, problem):
    problems = validate_tender(LoadTender(**{**tender, **change}), TODAY)
    assert any(problem in p for p in problems)


def test_valid_tender_has_no_problems(tender):
    assert validate_tender(LoadTender(**tender), TODAY) == []
