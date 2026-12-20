"""Deterministic checks on an extracted rate confirmation.

A document that fails any check is stored with status `needs_review` instead of
`accepted`; nothing downstream (payables, analytics) reads unaccepted rows.
"""

from __future__ import annotations

import re

from docpipe.schemas import RateConfirmation

TOTAL_TOLERANCE_USD = 1.0
STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC "
             "ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


def check(rc: RateConfirmation) -> list[str]:
    problems = []
    computed = rc.linehaul_usd + rc.fuel_surcharge_usd + sum(c.amount_usd for c in rc.accessorials)
    if abs(computed - rc.total_usd) > TOTAL_TOLERANCE_USD:
        problems.append(f"charges add up to {computed:.2f} but the total is {rc.total_usd:.2f}")
    if rc.delivery.date < rc.pickup.date:
        problems.append("delivery date is before pickup date")
    if not re.fullmatch(r"\d{5,8}", rc.carrier_mc):
        problems.append(f"carrier MC '{rc.carrier_mc}' is not 5-8 digits")
    for label, stop in (("pickup", rc.pickup), ("delivery", rc.delivery)):
        if stop.state.upper() not in STATES:
            problems.append(f"{label} state '{stop.state}' is not a US state")
    if not 0 < rc.weight_lbs <= 80000:
        problems.append(f"weight {rc.weight_lbs} lbs is outside 1-80,000")
    if rc.linehaul_usd <= 0:
        problems.append("linehaul must be positive")
    if not 0 <= rc.payment_terms_days <= 120:
        problems.append(f"payment terms {rc.payment_terms_days} days are outside 0-120")
    return problems
