"""Synthetic rate-confirmation PDFs with ground truth, in three different layouts.

Some documents are wrong on purpose (total does not match the charges, delivery
before pickup) so the validation step has something to catch. Company names and
MC numbers are random; no real broker or carrier data is used.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from fpdf import FPDF

CITIES = [("Dallas", "TX"), ("Laredo", "TX"), ("Atlanta", "GA"), ("Chicago", "IL"), ("Memphis", "TN"),
          ("Columbus", "OH"), ("Phoenix", "AZ"), ("Denver", "CO"), ("Kansas City", "MO"), ("Charlotte", "NC"),
          ("Jacksonville", "FL"), ("Fresno", "CA"), ("Reno", "NV"), ("Indianapolis", "IN"), ("Allentown", "PA")]
EQUIPMENT = ["dry van", "reefer", "flatbed", "step deck", "power only"]
EQUIP_PRINT = {"dry van": "53' Dry Van", "reefer": "53' Reefer", "flatbed": "48' Flatbed",
               "step deck": "Step Deck", "power only": "Power Only"}
A = ["Blue", "Prairie", "Summit", "Harbor", "Granite", "Northern", "Cedar", "Iron"]
B = ["Ridge", "Valley", "Creek", "Point", "River", "Peak", "Mesa", "Bay"]
ACCESSORIALS = ["Detention", "Lumper", "Stop Off", "Tarp", "Driver Assist", "Layover"]


def company(rng, kind: str) -> str:
    return f"{rng.choice(A)} {rng.choice(B)} {kind}"


def truth(rng, today: date, error: str | None) -> dict:
    (pc, ps), (dc, ds) = rng.sample(CITIES, 2)
    pickup = today + timedelta(days=rng.randint(1, 20))
    delivery = pickup + timedelta(days=rng.randint(0, 4))
    if error == "dates":
        delivery = pickup - timedelta(days=2)
    linehaul = float(rng.randint(12, 60) * 50)
    fuel = float(rng.choice([0, rng.randint(5, 40) * 10]))
    acc = [{"name": n, "amount_usd": float(rng.randint(2, 30) * 25)} for n in rng.sample(ACCESSORIALS, rng.choice([0, 0, 1, 2]))]
    total = linehaul + fuel + sum(a["amount_usd"] for a in acc)
    if error == "total":
        total += rng.choice([100.0, 250.0, -150.0])
    return {
        "load_number": f"{rng.choice(['L', 'RC', ''])}{rng.randint(1000000, 9999999)}",
        "broker_name": company(rng, "Logistics"), "carrier_name": company(rng, "Trucking LLC"),
        "carrier_mc": str(rng.randint(100000, 1499999)),
        "pickup": {"city": pc, "state": ps, "date": pickup.isoformat()},
        "delivery": {"city": dc, "state": ds, "date": delivery.isoformat()},
        "equipment": rng.choice(EQUIPMENT), "weight_lbs": rng.randint(8, 44) * 1000,
        "linehaul_usd": linehaul, "fuel_surcharge_usd": fuel, "accessorials": acc, "total_usd": total,
        "payment_terms_days": rng.choice([15, 30, 45]),
    }


def money(x: float) -> str:
    return f"${x:,.2f}"


def us_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.month:02d}/{d.day:02d}/{d.year}"


def layout_classic(pdf: FPDF, t: dict) -> None:
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "RATE CONFIRMATION", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", size=10)
    for k, v in [("Load #", t["load_number"]), ("Broker", t["broker_name"]), ("Carrier", t["carrier_name"]),
                 ("MC #", t["carrier_mc"]), ("Equipment", EQUIP_PRINT[t["equipment"]]),
                 ("Weight", f"{t['weight_lbs']:,} lbs")]:
        pdf.cell(40, 7, k + ":"); pdf.cell(0, 7, v, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for label, s in (("PICKUP", t["pickup"]), ("DELIVERY", t["delivery"])):
        pdf.set_font("Helvetica", "B", 11); pdf.cell(0, 7, label, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.cell(0, 6, f"{s['city']}, {s['state']}    Date: {us_date(s['date'])}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11); pdf.cell(0, 7, "CARRIER PAY", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    rows = [("Line Haul", t["linehaul_usd"])]
    if t["fuel_surcharge_usd"]:
        rows.append(("Fuel Surcharge", t["fuel_surcharge_usd"]))
    rows += [(a["name"], a["amount_usd"]) for a in t["accessorials"]]
    for name, amt in rows:
        pdf.cell(60, 6, name); pdf.cell(0, 6, money(amt), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(60, 7, "TOTAL"); pdf.cell(0, 7, money(t["total_usd"]), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    pdf.multi_cell(0, 5, f"Payment terms: Net {t['payment_terms_days']} upon receipt of signed POD and invoice. "
                         "Carrier agrees to the terms of the broker-carrier agreement on file.")


def layout_table(pdf: FPDF, t: dict) -> None:
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 9, f"{t['broker_name']} - Load Confirmation {t['load_number']}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 6, f"Carrier: {t['carrier_name']} (MC{t['carrier_mc']})", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    with pdf.table(col_widths=(25, 45, 30, 40)) as table:
        table.row(["Stop", "Location", "Date", "Notes"])
        table.row(["1 - PU", f"{t['pickup']['city']}, {t['pickup']['state']}", us_date(t["pickup"]["date"]), "FCFS 0800-1500"])
        table.row(["2 - DEL", f"{t['delivery']['city']}, {t['delivery']['state']}", us_date(t["delivery"]["date"]), "Appt required"])
    pdf.ln(3)
    pdf.cell(0, 6, f"Trailer: {EQUIP_PRINT[t['equipment']]}  |  Weight: {t['weight_lbs']} lb", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    with pdf.table(col_widths=(60, 40)) as table:
        table.row(["Charge", "Amount"])
        table.row(["Flat rate (linehaul)", money(t["linehaul_usd"])])
        table.row(["FSC", money(t["fuel_surcharge_usd"])])
        for a in t["accessorials"]:
            table.row([a["name"], money(a["amount_usd"])])
        table.row(["Total Carrier Pay", money(t["total_usd"])])
    pdf.ln(3)
    pdf.cell(0, 6, f"Terms: pay in {t['payment_terms_days']} days. Quick pay available at 3%.", new_x="LMARGIN", new_y="NEXT")


def layout_letter(pdf: FPDF, t: dict) -> None:
    pdf.set_font("Times", size=11)
    acc = "; ".join(f"{a['name']} {money(a['amount_usd'])}" for a in t["accessorials"]) or "none"
    fuel = money(t["fuel_surcharge_usd"]) if t["fuel_surcharge_usd"] else "included in linehaul"
    pdf.multi_cell(0, 6, (
        f"{t['broker_name']}\n\nTo: {t['carrier_name']}, MC# {t['carrier_mc']}\n\n"
        f"This confirms load {t['load_number']}. Your truck ({EQUIP_PRINT[t['equipment']]}) picks up "
        f"{t['weight_lbs']:,} pounds in {t['pickup']['city']}, {t['pickup']['state']} on {us_date(t['pickup']['date'])} "
        f"and delivers to {t['delivery']['city']}, {t['delivery']['state']} on {us_date(t['delivery']['date'])}.\n\n"
        f"Agreed linehaul is {money(t['linehaul_usd'])}; fuel surcharge {fuel}; accessorials: {acc}. "
        f"Total amount payable to carrier: {money(t['total_usd'])}, Net {t['payment_terms_days']}.\n\n"
        "Please sign and return within one hour.\n\nDispatch Desk"))


LAYOUTS = [layout_classic, layout_table, layout_letter]


def generate(out_dir: Path, n: int, seed: int, today: date) -> None:
    rng = random.Random(seed)
    err_rng = random.Random(seed + 1_000)  # separate stream: the planted-error rate does not depend on content draws
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "truth.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            error = err_rng.choices([None, "total", "dates"], weights=[80, 12, 8])[0]
            t = truth(rng, today, error)
            layout = LAYOUTS[i % len(LAYOUTS)]
            pdf = FPDF()
            pdf.add_page()
            layout(pdf, t)
            name = f"rc_{i:03d}.pdf"
            pdf.output(str(out_dir / name))
            f.write(json.dumps({"file": name, "layout": layout.__name__, "planted_error": error, "truth": t}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/rate_confirmations"))
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--today", default=date.today().isoformat())
    args = ap.parse_args()
    generate(args.out, args.n, args.seed, date.fromisoformat(args.today))
    print(f"{args.n} PDFs -> {args.out}")


if __name__ == "__main__":
    main()
