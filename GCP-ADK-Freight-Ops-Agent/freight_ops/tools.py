"""Function tools exposed to the agent.

Every number the agent reports comes from these functions. `submit_quote` is the
only side effect; it requires human confirmation whenever the deterministic
policy says so, and it is idempotent on (reference, rate).
"""

from __future__ import annotations

import hashlib
from datetime import date

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from freight_ops.config import get_store, today
from freight_ops.policy import decide_quote, validate_tender
from freight_ops.schemas import LoadTender

DECISIONS_KEY = "quote_decisions"
TENDERS_KEY = "tenders"


def get_lane_rate_stats(origin_state: str, destination_state: str, equipment: str, window_days: int = 90) -> dict:
    """Historical all-in rates (25th percentile, median, 75th percentile, count) for a lane.

    Args:
        origin_state: Two-letter pickup state, e.g. "TX".
        destination_state: Two-letter delivery state, e.g. "GA".
        equipment: One of dry van, reefer, flatbed, step deck, power only.
        window_days: How many days of history to use (default 90).
    """
    stats = get_store().lane_stats(origin_state.upper(), destination_state.upper(), equipment.lower(), window_days)
    return stats.model_dump()


def price_tender(tender: dict, tool_context: ToolContext, proposed_rate_usd: float | None = None) -> dict:
    """Validate an extracted load tender and compute the policy price and approval decision.

    Call this after extracting the tender. Returns validation problems, lane history,
    the suggested rate with its allowed band, and whether a human must approve.

    Args:
        tender: The extracted tender, with the fields of the LoadTender schema.
        proposed_rate_usd: Optional rate to evaluate instead of the suggested one
            (for example the rate the shipper offered).
    """
    try:
        load = LoadTender.model_validate(tender)
    except ValidationError as exc:
        return {"status": "invalid", "problems": [e["msg"] + " at " + ".".join(map(str, e["loc"])) for e in exc.errors()]}
    problems = validate_tender(load, today())
    if problems:
        return {"status": "invalid", "problems": problems}
    stats = get_store().lane_stats(load.pickup_state.upper(), load.delivery_state.upper(), load.equipment, 90)
    decision = decide_quote(load, stats, proposed_rate_usd)
    tool_context.state[f"{TENDERS_KEY}.{load.reference}"] = load.model_dump(mode="json")
    tool_context.state[f"{DECISIONS_KEY}.{load.reference}"] = decision.model_dump(mode="json")
    return {"status": "ok", "lane": stats.model_dump(), "decision": decision.model_dump()}


def _needs_approval(reference: str, rate_usd: float, tool_context: ToolContext) -> bool:
    """Ask a human unless this exact rate was priced and cleared by the policy."""
    decision = tool_context.state.get(f"{DECISIONS_KEY}.{reference}")
    tender = tool_context.state.get(f"{TENDERS_KEY}.{reference}")
    if not decision or not tender:
        return True  # never quote something that was not priced in this session
    if decision["needs_human_approval"]:
        return True
    floor, ceiling = decision["floor_usd"], decision["ceiling_usd"]
    return floor is None or ceiling is None or not (floor <= rate_usd <= ceiling)


def submit_quote(reference: str, rate_usd: float, tool_context: ToolContext) -> dict:
    """Send a rate quote to the shipper for a tender that was priced with price_tender.

    A human must approve the call when the policy flags the tender or the rate is
    outside the allowed band; the runtime asks for that confirmation.

    Args:
        reference: The tender reference used in price_tender.
        rate_usd: The all-in rate to quote, in US dollars.
    """
    tender = tool_context.state.get(f"{TENDERS_KEY}.{reference}")
    if not tender:
        return {"status": "error", "message": f"tender {reference} was not priced in this session"}
    quote_id = hashlib.sha256(f"{reference}|{rate_usd:.2f}".encode()).hexdigest()[:20]
    confirmation = tool_context.tool_confirmation
    approved_by = "human" if confirmation and confirmation.confirmed else "policy"
    created = get_store().save_quote({
        "quote_id": quote_id, "reference": reference, "rate_usd": round(rate_usd, 2),
        "approved_by": approved_by, "tender": tender, "quoted_on": date.isoformat(today()),
    })
    return {"status": "sent" if created else "already_sent", "quote_id": quote_id, "approved_by": approved_by}


lane_stats_tool = FunctionTool(get_lane_rate_stats)
price_tender_tool = FunctionTool(price_tender)
submit_quote_tool = FunctionTool(submit_quote, require_confirmation=_needs_approval)
