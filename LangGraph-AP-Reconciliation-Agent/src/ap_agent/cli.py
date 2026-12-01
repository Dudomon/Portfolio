"""`ap-agent`: run reconciliations from the command line, plus an end-to-end demo.

ap-agent demo                      # scripted walkthrough, including a simulated restart
ap-agent start data/sample_invoices/price_variance.json
ap-agent pending
ap-agent review <run_id> --action approve --reviewer jane
ap-agent status <run_id>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from ap_agent.domain import InvoiceEdits, ReviewAction, ReviewDecision
from ap_agent.logging_setup import configure_logging
from ap_agent.service import ReconciliationService, RunView
from ap_agent.settings import Settings


def _print_view(view: RunView, *, verbose: bool = True) -> None:
    print(f"  run       {view.run_id}")
    print(f"  invoice   {view.invoice_number}  {view.total} {view.currency}")
    print(
        f"  status    {view.status.value}" + (f" (by {view.decided_by})" if view.decided_by else "")
    )
    print(f"  path      {' > '.join(view.visited)}  [{view.steps} steps]")
    for d in view.discrepancies:
        flag = "BLOCKING" if d["blocking"] else "info    "
        print(f"  {flag}  {d['code']}: {d['message']}")
    if view.failure:
        print(f"  failure   {view.failure['code']}: {view.failure['message']}")
    if view.payment:
        p = view.payment
        print(f"  payment   {p['amount']} {p['currency']} queued, approved by {p['approved_by']}")
    if view.rejection:
        print(f"  rejected  {view.rejection['reason']}")
    if verbose and view.pending_review:
        review = view.pending_review
        print(f"  REVIEW    reasons: {', '.join(review['reasons'])}")
        brief = review.get("brief")
        if brief:
            print(f"  brief     {brief['summary']}")
            print(f"  suggests  {brief['recommended_action']}")
            if brief.get("supplier_query"):
                body = brief["supplier_query"]["body"].replace("\n", "\n            ")
                print(f"  draft     {body}")


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def cmd_demo(settings: Settings, data_dir: Path) -> int:
    """Walk through auto-approval, a pause, a simulated restart, a resume and a duplicate."""
    if data_dir.exists():
        shutil.rmtree(data_dir)
    settings = settings.model_copy(update={"data_dir": data_dir})
    samples = Path("data/sample_invoices")

    print("\n== 1. Invoice within tolerance: expected auto-approval ==")
    service = ReconciliationService.from_settings(settings)
    _print_view(service.start(_load(samples / "within_tolerance.json"), run_id="demo-1"))

    print("\n== 2. Unit price 8.5 % above PO: expected pause for human review ==")
    view = service.start(_load(samples / "price_variance.json"), run_id="demo-2")
    _print_view(view)
    service.close()

    print("\n== 3. Process restart: new service, same SQLite files ==")
    service = ReconciliationService.from_settings(settings)
    pending = service.pending_reviews()
    print(f"  pending reviews after restart: {[p.run_id for p in pending]}")

    print("\n== 4. Reviewer approves; graph resumes from the on-disk checkpoint ==")
    decision = ReviewDecision(
        action=ReviewAction.APPROVE,
        reviewer="demo.reviewer",
        comment="Price increase confirmed by buyer (synthetic).",
    )
    _print_view(service.resume("demo-2", decision))

    print("\n== 5. Same invoice resubmitted as 'bl/2026/0102': expected duplicate rejection ==")
    _print_view(service.start(_load(samples / "duplicate_of_price_variance.json"), run_id="demo-3"))

    payments = service.payments()
    print(f"\n== Payments queued: {len(payments)} ==")
    for p in payments:
        print(f"  {p.run_id}: {p.invoice_number} {p.amount} {p.currency} by {p.approved_by}")
    service.close()
    print(f"\nData and checkpoints: {data_dir.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ap-agent", description="AP reconciliation agent")
    parser.add_argument("--data-dir", type=Path, help="Override AP_DATA_DIR.")
    parser.add_argument("--log-level", default=None, help="Override LOG_LEVEL.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Scripted end-to-end walkthrough (resets its data dir).")
    demo.add_argument("--demo-dir", type=Path, default=Path("var/demo"))

    start = sub.add_parser("start", help="Start a reconciliation from an invoice JSON file.")
    start.add_argument("invoice", type=Path)
    start.add_argument("--run-id")

    status = sub.add_parser("status", help="Show a run.")
    status.add_argument("run_id")

    sub.add_parser("pending", help="List runs waiting for review.")

    review = sub.add_parser("review", help="Submit a review decision and resume the run.")
    review.add_argument("run_id")
    review.add_argument("--action", choices=[a.value for a in ReviewAction], required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--comment")
    review.add_argument(
        "--edits", help='JSON, e.g. \'{"lines":[{"invoice_line":1,"quantity":"8"}]}\''
    )

    args = parser.parse_args(argv)
    settings = Settings()
    if args.data_dir:
        settings = settings.model_copy(update={"data_dir": args.data_dir})
    level = args.log_level or ("WARNING" if args.command == "demo" else settings.log_level)
    configure_logging(level, "text" if args.command == "demo" else settings.log_format)

    if args.command == "demo":
        return cmd_demo(settings, args.demo_dir)

    service = ReconciliationService.from_settings(settings)
    try:
        if args.command == "start":
            _print_view(service.start(_load(args.invoice), run_id=args.run_id))
        elif args.command == "status":
            _print_view(service.get(args.run_id))
        elif args.command == "pending":
            for view in service.pending_reviews():
                reasons = ", ".join((view.pending_review or {}).get("reasons", []))
                print(
                    f"{view.run_id}  {view.invoice_number}  {view.total} {view.currency}  {reasons}"
                )
        elif args.command == "review":
            edits = InvoiceEdits.model_validate_json(args.edits) if args.edits else None
            decision = ReviewDecision(
                action=ReviewAction(args.action),
                reviewer=args.reviewer,
                comment=args.comment,
                edits=edits,
            )
            _print_view(service.resume(args.run_id, decision))
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
