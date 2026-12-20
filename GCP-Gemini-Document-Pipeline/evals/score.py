"""Compare what landed in BigQuery with the synthetic ground truth.

    python evals/score.py --rows rows.json --truth data/rate_confirmations/truth.jsonl --out evals/results

`rows.json` is the output of:
    bq query --format=json --max_rows=1000 --use_legacy_sql=false \\
      "SELECT doc_id, status, problems, TO_JSON_STRING(record) AS record, input_tokens, output_tokens,
              latency_seconds, attempt FROM docpipe.documents"
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

SCALARS = ["load_number", "broker_name", "carrier_name", "carrier_mc", "equipment", "weight_lbs", "linehaul_usd",
           "fuel_surcharge_usd", "total_usd", "payment_terms_days"]

# gemini-3.5-flash on Vertex AI, standard tier, USD per 1M tokens, as listed by third-party price
# trackers in December 2026. Check Google's pricing page before relying on it.
PRICE_IN, PRICE_OUT = 1.50, 9.00


def norm(v):
    if isinstance(v, str):
        try:
            return round(float(v.replace(",", "").replace("$", "")), 2)
        except ValueError:
            return v.strip().lower()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 2)
    return v


def field_matches(pred: dict, truth: dict) -> dict[str, bool]:
    out = {k: norm(pred.get(k)) == norm(truth[k]) for k in SCALARS}
    for stop in ("pickup", "delivery"):
        for k in ("city", "state", "date"):
            out[f"{stop}.{k}"] = norm((pred.get(stop) or {}).get(k)) == norm(truth[stop][k])
    acc = lambda xs: sorted((x["name"].lower(), round(float(x["amount_usd"]), 2)) for x in xs)
    out["accessorials"] = acc(pred.get("accessorials") or []) == acc(truth["accessorials"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--truth", type=Path, default=Path("data/rate_confirmations/truth.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("evals/results"))
    args = ap.parse_args()

    truth = {json.loads(l)["file"]: json.loads(l) for l in args.truth.read_text(encoding="utf-8").splitlines()}
    rows = json.loads(args.rows.read_text(encoding="utf-8"))
    by_file = {}
    for r in rows:
        name = r["doc_id"].split("/")[-1].split("#")[0]
        by_file.setdefault(name, []).append(r)

    per_doc, fields, statuses = [], Counter(), Counter()
    for name, t in truth.items():
        got = by_file.get(name, [])
        if not got:
            per_doc.append({"file": name, "status": "missing"})
            statuses["missing"] += 1
            continue
        r = got[0]
        statuses[r["status"]] += 1
        record = json.loads(r["record"]) if r.get("record") else {}
        fm = field_matches(record, t["truth"]) if record else {}
        fields.update(k for k, ok in fm.items() if ok)
        flagged = r["status"] == "needs_review"
        per_doc.append({"file": name, "layout": t["layout"], "planted_error": t["planted_error"], "status": r["status"],
                        "exact": bool(fm) and all(fm.values()), "wrong_fields": [k for k, ok in fm.items() if not ok],
                        "flag_correct": flagged == bool(t["planted_error"]), "problems": r.get("problems")})

    extracted = [d for d in per_doc if "exact" in d]
    n_fields = len(extracted) * (len(SCALARS) + 7)
    tokens_in = sum(int(r.get("input_tokens") or 0) for r in rows)
    tokens_out = sum(int(r.get("output_tokens") or 0) for r in rows)
    latencies = sorted(float(r["latency_seconds"]) for r in rows if r.get("latency_seconds") is not None)
    layouts = sorted({d["layout"] for d in extracted})
    summary = {
        "documents": len(truth),
        "rows_in_bigquery": len(rows),
        "duplicate_rows": len(rows) - len(by_file),
        "status": dict(statuses),
        "field_accuracy_pct": round(100 * sum(fields.values()) / n_fields, 1) if n_fields else None,
        "exact_record_pct": round(100 * sum(d["exact"] for d in extracted) / len(extracted), 1) if extracted else None,
        "exact_by_layout_pct": {l: round(100 * sum(d["exact"] for d in extracted if d["layout"] == l)
                                         / sum(d["layout"] == l for d in extracted), 1) for l in layouts},
        "review_flag_correct_pct": round(100 * sum(d["flag_correct"] for d in extracted) / len(extracted), 1) if extracted else None,
        "planted_errors_caught": f"{sum(1 for d in extracted if d['planted_error'] and d['status'] == 'needs_review')}"
                                 f"/{sum(1 for d in extracted if d['planted_error'])}",
        "false_review_flags": sum(1 for d in extracted if not d["planted_error"] and d["status"] == "needs_review"),
        "upload_to_row_latency_s": {"p50": latencies[len(latencies) // 2], "p95": latencies[int(len(latencies) * 0.95) - 1],
                                    "max": latencies[-1]} if latencies else None,
        "tokens": {"input": tokens_in, "output": tokens_out},
        "estimated_model_cost_usd_per_1000_docs": round((tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
                                                        / max(len(rows), 1) * 1000, 2),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(args.out / "documents.jsonl", "w", encoding="utf-8") as f:
        for d in per_doc:
            f.write(json.dumps(d) + "\n")
    print(json.dumps(summary, indent=2))
    for d in per_doc:
        if d.get("wrong_fields") or not d.get("flag_correct", True) or d["status"] in ("missing", "failed"):
            print(d)


if __name__ == "__main__":
    main()
