"""Synthetic freight load-tender emails with ground-truth JSON.

Every example is generated from a random load record and one of several email
templates. Company names are random word combinations, not real businesses.
TEST examples use templates that never appear in TRAIN or VAL, so the test score
measures generalization to new wording, not memorized phrasing.

Output: <out>/{train,val,test}.jsonl with {"email": str, "target": dict, "template": str}
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

FIELDS = [
    "reference", "shipper", "pickup_city", "pickup_state", "pickup_date",
    "delivery_city", "delivery_state", "delivery_date", "equipment",
    "weight_lbs", "commodity", "rate_usd", "hazmat", "temperature_f",
]
EQUIPMENT = ["dry van", "reefer", "flatbed", "step deck", "power only"]
EQUIPMENT_ALIASES = {
    "dry van": ["dry van", "53' dry van", "van", "53ft van"],
    "reefer": ["reefer", "53' reefer", "refrigerated trailer", "temp-controlled reefer"],
    "flatbed": ["flatbed", "48' flatbed", "flat"],
    "step deck": ["step deck", "stepdeck", "drop deck"],
    "power only": ["power only", "PO", "power-only"],
}
CITIES = [
    ("Dallas", "TX"), ("Houston", "TX"), ("Laredo", "TX"), ("Atlanta", "GA"), ("Savannah", "GA"),
    ("Chicago", "IL"), ("Joliet", "IL"), ("Memphis", "TN"), ("Nashville", "TN"), ("Columbus", "OH"),
    ("Cincinnati", "OH"), ("Phoenix", "AZ"), ("Denver", "CO"), ("Kansas City", "MO"), ("St. Louis", "MO"),
    ("Charlotte", "NC"), ("Raleigh", "NC"), ("Jacksonville", "FL"), ("Miami", "FL"), ("Orlando", "FL"),
    ("Fresno", "CA"), ("Ontario", "CA"), ("Stockton", "CA"), ("Reno", "NV"), ("Salt Lake City", "UT"),
    ("Indianapolis", "IN"), ("Louisville", "KY"), ("Omaha", "NE"), ("Des Moines", "IA"), ("Allentown", "PA"),
]
COMMODITIES = {
    "dry van": ["paper products", "canned goods", "auto parts", "household goods", "bottled water", "retail freight"],
    "reefer": ["frozen chicken", "fresh produce", "dairy", "ice cream", "frozen vegetables", "fresh berries"],
    "flatbed": ["steel coils", "lumber", "rebar", "pipe", "machinery"],
    "step deck": ["construction equipment", "tractor", "transformer", "machinery"],
    "power only": ["preloaded trailer", "empty trailer reposition", "drop trailer freight"],
}
HAZMAT_COMMODITIES = ["paint (class 3)", "lithium batteries (class 9)", "corrosive cleaner (class 8)"]
NAME_A = ["Blue", "Prairie", "Summit", "Harbor", "Red", "Granite", "Golden", "Northern", "Lone", "Silver", "Cedar", "Iron"]
NAME_B = ["Ridge", "Valley", "Creek", "Point", "Oak", "River", "Lake", "Field", "Peak", "Mesa", "Pine", "Bay"]
NAME_C = ["Foods", "Logistics", "Supply Co", "Manufacturing", "Farms", "Distribution", "Steel", "Packaging"]
PEOPLE = ["Mike", "Sarah", "Dana", "Luis", "Kim", "Tony", "Rachel", "Omar", "Jess", "Brian"]


def random_load(rng: random.Random, year: int) -> tuple[dict, date]:
    """Return (record, email_sent_date). All dates fall in `year` (no rollover ambiguity)."""
    sent = date(year, 1, 15) + timedelta(days=rng.randint(0, 300))
    pickup = sent + timedelta(days=rng.randint(1, 10))
    delivery = pickup + timedelta(days=rng.randint(0, 5))
    equipment = rng.choice(EQUIPMENT)
    hazmat = equipment in ("dry van", "flatbed") and rng.random() < 0.12
    commodity = rng.choice(HAZMAT_COMMODITIES) if hazmat else rng.choice(COMMODITIES[equipment])
    origin, dest = rng.sample(CITIES, 2)
    record = {
        "reference": f"{rng.choice(['LD', 'PO', 'BOL', 'REF', ''])}{rng.randint(100000, 9999999)}",
        "shipper": f"{rng.choice(NAME_A)} {rng.choice(NAME_B)} {rng.choice(NAME_C)}",
        "pickup_city": origin[0], "pickup_state": origin[1], "pickup_date": pickup.isoformat(),
        "delivery_city": dest[0], "delivery_state": dest[1], "delivery_date": delivery.isoformat(),
        "equipment": equipment,
        "weight_lbs": rng.choice([rng.randint(8, 45) * 1000, rng.randint(8000, 45000)]),
        "commodity": commodity,
        "rate_usd": None if rng.random() < 0.25 else rng.randint(6, 60) * 50,
        "hazmat": hazmat,
        "temperature_f": rng.choice([-10, 0, 28, 34, 36, 38]) if equipment == "reefer" else None,
    }
    if rng.random() < 0.1:
        record["delivery_date"] = None  # "deliver ASAP / TBD"
    return record, sent


# ------------------------------------------------------------------ surface forms
def fmt_date(rng: random.Random, iso: str) -> str:
    d = date.fromisoformat(iso)
    return rng.choice([
        f"{d.month}/{d.day}", f"{d.month:02d}/{d.day:02d}/{d.year}", d.strftime("%b %d").replace(" 0", " "),
        d.strftime("%A %m/%d"), d.strftime("%B %d").replace(" 0", " ") + _suffix(d.day), d.isoformat(),
    ])


def _suffix(day: int) -> str:
    return "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def fmt_weight(rng: random.Random, w: int) -> str:
    options = [f"{w:,} lbs", f"{w} lbs", f"{w:,}#"]
    if w % 1000 == 0:
        options += [f"{w // 1000}k lbs", f"{w // 1000}K"]
    return rng.choice(options)


def fmt_rate(rng: random.Random, r: int | None) -> str:
    if r is None:
        return rng.choice(["rate TBD", "please send your best rate", "open to offers", "need a quote"])
    return rng.choice([f"${r:,}", f"${r:,} all-in", f"{r} USD flat", f"rate ${r:,}.00 incl. fuel"])


def fmt_equipment(rng: random.Random, e: str) -> str:
    return rng.choice(EQUIPMENT_ALIASES[e])


def fmt_temp(t: int | None) -> str:
    return "" if t is None else f"Temp: {t}F continuous"


def _ctx(rng, rec):
    return {
        "ref": rec["reference"], "shipper": rec["shipper"],
        "origin": f"{rec['pickup_city']}, {rec['pickup_state']}", "dest": f"{rec['delivery_city']}, {rec['delivery_state']}",
        "pu": fmt_date(rng, rec["pickup_date"]),
        "del": fmt_date(rng, rec["delivery_date"]) if rec["delivery_date"] else rng.choice(["ASAP", "TBD", "flexible"]),
        "eq": fmt_equipment(rng, rec["equipment"]), "wt": fmt_weight(rng, rec["weight_lbs"]),
        "com": rec["commodity"], "rate": fmt_rate(rng, rec["rate_usd"]),
        "haz": "HAZMAT - placards required" if rec["hazmat"] else rng.choice(["Non-hazmat", "No hazmat", ""]),
        "temp": fmt_temp(rec["temperature_f"]), "name": rng.choice(PEOPLE),
    }


# ---------------------------------------------------------------------- templates
def t_bullets(c):
    return (f"Subject: Load {c['ref']} - {c['origin']} to {c['dest']}\n\nHi team,\n\nNew load from {c['shipper']}:\n"
            f"- Ref: {c['ref']}\n- Pick up: {c['origin']} on {c['pu']}\n- Deliver: {c['dest']} by {c['del']}\n"
            f"- Equipment: {c['eq']}\n- Weight: {c['wt']}\n- Commodity: {c['com']}\n- {c['haz']}\n{c['temp']}\n"
            f"- Rate: {c['rate']}\n\nThanks,\n{c['name']}")


def t_paragraph(c):
    return (f"Subject: Available freight\n\nGood morning, we at {c['shipper']} have {c['wt']} of {c['com']} "
            f"picking up in {c['origin']} {c['pu']} going to {c['dest']}, delivery {c['del']}. Needs a {c['eq']}. "
            f"{c['temp']} {c['haz']}. Our reference is {c['ref']}. {c['rate']}.\n\n{c['name']}")


def t_table(c):
    return (f"Subject: RFQ {c['ref']}\n\nShipper | {c['shipper']}\nOrigin | {c['origin']}\nPU Date | {c['pu']}\n"
            f"Destination | {c['dest']}\nDEL Date | {c['del']}\nTrailer | {c['eq']}\nWeight | {c['wt']}\n"
            f"Product | {c['com']}\nNotes | {c['haz']} {c['temp']}\nRate | {c['rate']}\n\n-- {c['name']}, dispatch")


def t_short(c):
    return (f"Subject: {c['eq']} needed {c['pu']}\n\n{c['origin']} -> {c['dest']}, {c['wt']} {c['com']}, "
            f"pu {c['pu']} del {c['del']}. {c['temp']} {c['haz']} {c['rate']}. ref# {c['ref']} ({c['shipper']})")


def t_forwarded(c):
    return (f"Subject: FW: shipment request\n\n{c['name']} - can you cover this?\n\n---------- Forwarded message ---------\n"
            f"From: logistics@example.com\nSubject: shipment request\n\nPlease quote the following for {c['shipper']}. "
            f"Load number {c['ref']}. Origin {c['origin']}, ready {c['pu']}. Consignee in {c['dest']}, "
            f"must deliver {c['del']}. {c['eq']}, {c['wt']}, {c['com']}. {c['haz']} {c['temp']}. {c['rate']}.")


def t_numbered(c):
    return (f"Subject: Tender {c['ref']}\n\n1) Customer: {c['shipper']}\n2) Shipper location: {c['origin']}\n"
            f"3) Ship date: {c['pu']}\n4) Receiver location: {c['dest']}\n5) Due: {c['del']}\n6) Mode: {c['eq']}\n"
            f"7) Gross weight: {c['wt']}\n8) Description: {c['com']} {c['haz']}\n9) {c['temp']}\n10) Pay: {c['rate']}\n")


def t_chatty(c):
    return (f"Subject: quick one\n\nHey! Hope your week is going well. Got a {c['eq']} load for you — {c['com']}, "
            f"{c['wt']}. It loads at {c['shipper']} in {c['origin']} on {c['pu']} and delivers to {c['dest']} {c['del']}. "
            f"{c['temp']} {c['haz']} We're thinking {c['rate']}. Ref {c['ref']}. Let me know!\n{c['name']}")


def t_kv_inline(c):
    return (f"Subject: load info\n\nREF={c['ref']}; SHIPPER={c['shipper']}; FROM={c['origin']}; PICKUP={c['pu']}; "
            f"TO={c['dest']}; DELIVERY={c['del']}; EQUIP={c['eq']}; WT={c['wt']}; COMMODITY={c['com']}; "
            f"{c['haz']}; {c['temp']}; RATE={c['rate']}")


# Held-out wording, used only for TEST.
def t_test_story(c):
    return (f"Subject: Need coverage\n\nWe have a customer, {c['shipper']}, with {c['com']} ({c['wt']}) sitting at their "
            f"{c['origin']} warehouse. Earliest pickup is {c['pu']}; the receiver in {c['dest']} wants it {c['del']}. "
            f"Trailer type: {c['eq']}. {c['temp']} {c['haz']}. Budget: {c['rate']}. Please reference {c['ref']} on all docs.")


def t_test_reverse(c):
    return (f"Subject: {c['dest']} delivery\n\nDelivering to {c['dest']} on {c['del']}, origin {c['origin']} with pickup "
            f"{c['pu']}. Shipper: {c['shipper']}. {c['wt']} / {c['com']} / {c['eq']}. {c['haz']} {c['temp']} "
            f"Offer: {c['rate']}. Order {c['ref']}.\nRegards, {c['name']}")


def t_test_csv(c):
    return (f"Subject: lane request\n\nref,shipper,origin,pickup,destination,delivery,equipment,weight,commodity,rate\n"
            f"{c['ref']},{c['shipper']},\"{c['origin']}\",{c['pu']},\"{c['dest']}\",{c['del']},{c['eq']},{c['wt']},"
            f"{c['com']},{c['rate']}\nnotes: {c['haz']} {c['temp']}")


TRAIN_TEMPLATES = [t_bullets, t_paragraph, t_table, t_short, t_forwarded, t_numbered, t_chatty, t_kv_inline]
TEST_TEMPLATES = [t_test_story, t_test_reverse, t_test_csv]


def make_example(rng: random.Random, template, year: int) -> dict:
    record, sent = random_load(rng, year)
    body = template(_ctx(rng, record))
    body = "\n".join(line.rstrip() for line in body.split("\n"))
    email = f"Date: {sent.strftime('%a, %d %b %Y')}\n{body}"
    return {"email": email, "target": record, "template": template.__name__}


def generate(out_dir: Path, n_train: int, n_val: int, n_test: int, seed: int = 7, year: int = 2026) -> None:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": (n_train, TRAIN_TEMPLATES), "val": (n_val, TRAIN_TEMPLATES), "test": (n_test, TEST_TEMPLATES)}
    for split, (n, templates) in splits.items():
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps(make_example(rng, rng.choice(templates), year)) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/extraction"))
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    generate(args.out_dir, args.n_train, args.n_val, args.n_test, args.seed)


if __name__ == "__main__":
    main()
