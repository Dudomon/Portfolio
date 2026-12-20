"""Pricing and approval policy: plain, tested Python, no model involved.

The model gathers facts and drafts text. Prices, bands and the decision to stop
for a human are computed here, so they are reproducible and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from freight_ops.schemas import LaneStats, LoadTender, QuoteDecision


@dataclass(frozen=True)
class PricingPolicy:
    min_history_loads: int = 5          # fewer comparable loads -> no automatic price
    hazmat_premium: float = 0.15        # hazmat adds 15% to the lane median
    reefer_premium: float = 0.0         # reefer is priced from reefer history already
    max_auto_quote_usd: float = 6000.0  # above this a human signs off
    band_tolerance: float = 0.10        # quotes outside [p25, p75] +/- 10% need approval
    max_weight_lbs: int = 45000         # legal limit without permits for a standard trailer


DEFAULT_POLICY = PricingPolicy()


def validate_tender(tender: LoadTender, today: date) -> list[str]:
    """Business-rule problems that must be fixed before quoting (empty list = valid)."""
    problems = []
    if tender.weight_lbs <= 0:
        problems.append("weight must be a positive number of pounds")
    if tender.pickup_date < today:
        problems.append(f"pickup date {tender.pickup_date} is in the past")
    if tender.delivery_date and tender.delivery_date < tender.pickup_date:
        problems.append("delivery date is before pickup date")
    if tender.equipment == "reefer" and tender.temperature_f is None:
        problems.append("reefer load without a temperature setting")
    if tender.equipment != "reefer" and tender.temperature_f is not None:
        problems.append("temperature given for non-refrigerated equipment")
    if tender.pickup_state.upper() == tender.delivery_state.upper() and tender.pickup_city.lower() == tender.delivery_city.lower():
        problems.append("origin and destination are the same city")
    return problems


def decide_quote(tender: LoadTender, stats: LaneStats, proposed_rate_usd: float | None,
                 policy: PricingPolicy = DEFAULT_POLICY) -> QuoteDecision:
    """Suggest a rate from lane history and decide whether a human must approve it."""
    reasons: list[str] = []
    suggested = floor = ceiling = None

    if stats.loads >= policy.min_history_loads and stats.median_usd is not None:
        premium = policy.hazmat_premium if tender.hazmat else 0.0
        suggested = round(stats.median_usd * (1 + premium), -1)
        floor = round((stats.p25_usd or stats.median_usd) * (1 + premium) * (1 - policy.band_tolerance), 2)
        ceiling = round((stats.p75_usd or stats.median_usd) * (1 + premium) * (1 + policy.band_tolerance), 2)
    else:
        reasons.append(f"only {stats.loads} comparable loads in the last {stats.window_days} days")

    rate = proposed_rate_usd if proposed_rate_usd is not None else suggested
    if rate is None:
        reasons.append("no rate to quote")
    else:
        if floor is not None and rate < floor:
            reasons.append(f"rate {rate:.2f} is below the lane floor {floor:.2f}")
        if ceiling is not None and rate > ceiling:
            reasons.append(f"rate {rate:.2f} is above the lane ceiling {ceiling:.2f}")
        if rate > policy.max_auto_quote_usd:
            reasons.append(f"rate {rate:.2f} exceeds the automatic quote limit {policy.max_auto_quote_usd:.2f}")
    if tender.hazmat:
        reasons.append("hazmat load")
    if tender.weight_lbs > policy.max_weight_lbs:
        reasons.append(f"weight {tender.weight_lbs} lbs exceeds {policy.max_weight_lbs} lbs")

    return QuoteDecision(reference=tender.reference, suggested_rate_usd=suggested, floor_usd=floor,
                         ceiling_usd=ceiling, needs_human_approval=bool(reasons), reasons=reasons)
