"""Prompt, JSON parsing and scoring for load-tender extraction."""

from __future__ import annotations

import json
import re

from ptgpt.finetune.synth_emails import EQUIPMENT, FIELDS

SYSTEM_PROMPT = (
    "You extract freight load details from emails. Reply with ONE JSON object and nothing else, "
    "with exactly these keys:\n"
    "reference (string, as written), shipper (string), pickup_city (city name only), pickup_state (2-letter), "
    "pickup_date (YYYY-MM-DD), delivery_city (city name only), delivery_state (2-letter), delivery_date (YYYY-MM-DD or null "
    "if ASAP/TBD/flexible), equipment (one of: " + ", ".join(EQUIPMENT) + "), weight_lbs (integer), "
    "commodity (string, without hazmat notes), rate_usd (number, or null if no rate is offered), "
    "hazmat (true/false), temperature_f (integer, or null if not given).\n"
    "Dates without a year use the year of the email's Date header."
)


def build_messages(email: str, shots: list[dict] | None = None) -> list[dict]:
    """Chat messages; `shots` are solved examples inserted as prior user/assistant turns."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in shots or []:
        messages += [{"role": "user", "content": shot["email"]},
                     {"role": "assistant", "content": target_text(shot["target"])}]
    return messages + [{"role": "user", "content": email}]


def target_text(target: dict) -> str:
    return json.dumps({k: target[k] for k in FIELDS}, ensure_ascii=False)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict | None:
    """Parse the first {...} block; None if the model did not produce valid JSON."""
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _norm(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "null", "none", "n/a"):
            return None
        try:
            return float(text.replace(",", "").replace("$", ""))
        except ValueError:
            return " ".join(text.split())
    return value


def field_matches(pred: dict | None, target: dict) -> dict[str, bool]:
    if pred is None:
        return {k: False for k in FIELDS}
    return {k: _norm(pred.get(k)) == _norm(target[k]) for k in FIELDS}


def aggregate(results: list[dict[str, bool]], valid: list[bool]) -> dict:
    n = len(results)
    per_field = {k: round(100 * sum(r[k] for r in results) / n, 1) for k in FIELDS}
    return {
        "examples": n,
        "valid_json_pct": round(100 * sum(valid) / n, 1),
        "field_accuracy_pct": round(sum(per_field.values()) / len(FIELDS), 1),
        "exact_record_pct": round(100 * sum(all(r.values()) for r in results) / n, 1),
        "per_field_pct": per_field,
    }
