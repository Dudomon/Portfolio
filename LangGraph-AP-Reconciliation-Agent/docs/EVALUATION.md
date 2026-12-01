# Evaluation

The evaluation suite answers one question: **does the agent take the right path for the
right reason?** For an AP agent the final status alone is a weak signal. An invoice can end
`approved` because the match was clean, because a reviewer accepted a variance, or because
a routing bug skipped the review. Only the first two are correct, and only the trajectory
tells them apart. So every scenario is scored on its outcome *and* on how it got there.

> **What these numbers measure.** The suite runs offline with `FakeLLM`, a scripted,
> deterministic stand-in for a model. A 100 % score means the graph, the deterministic
> rules, the routing, the interrupt handling and the side-effect guards behave as specified
> on 25 synthetic scenarios. It does **not** measure how well any real model classifies
> line descriptions or writes reviewer briefs. No real-model evaluation has been run.

## Dataset

[`evals/golden.jsonl`](../evals/golden.jsonl), one scenario per line, 25 scenarios over the
synthetic master data in [`data/seed.json`](../data/seed.json). Each scenario contains:

| Field | Meaning |
| --- | --- |
| `invoice` | The extracted supplier invoice, exactly as the API would receive it |
| `review_script` | Reviewer decisions, applied in order each time the run pauses |
| `expected.route` | The agent's own first-pass decision: `auto_approve`, `auto_reject`, `human_review` or `failed` |
| `expected.final_status` | Status after the scripted reviews: `approved`, `rejected` or `failed` (plus `failure_code`) |
| `expected.discrepancies` | First-pass discrepancies as a set of `(code, blocking)` pairs |
| `expected.payment_released` | Whether exactly one payment, or none, must exist at the end |
| `trajectory` | Properties of the path (below) |

Coverage by theme:

| Theme | Scenarios |
| --- | --- |
| Clean and partial matches | `clean_match`, `partial_invoice` |
| Price tolerance | within, exact 2.00 % boundary, beyond (approved), within % but over the per-line cap and over the approval limit (rejected) |
| Quantity / receipts | short receipt rejected, short receipt fixed by a reviewer edit, no receipt at all |
| Duplicates | exact (reformatted number), suspected (same supplier, date, total; different number) |
| Purchase order | no PO reference fixed by an edit, PO not found, PO closed, currency mismatch |
| Supplier | wrong supplier for the PO, unknown VAT id, blocked supplier, reviewer approves an unknown supplier (payment guard must refuse) |
| Line pairing by the model | descriptions without SKUs paired correctly; a service line not on the PO stays unpaired |
| Invoice integrity | arithmetic error (subtotal), malformed extraction (non-numeric quantity) |
| Bounded loop | three edits that never fix the problem exhaust the review-round limit |

### Trajectory properties

| Property | Example | Checks |
| --- | --- | --- |
| `must_visit` / `must_not_visit` | `duplicate_exact` must not visit `fetch_documents` | node names, validated against the graph at load time |
| `must_call` / `must_not_call` | `clean_match` must not call `llm:explain_discrepancies` | tool, model and side-effect calls recorded in state as `kind:name` |
| `node_counts` | `short_receipt_edited`: `fetch_documents` x2, `human_review` x1 | exact visit counts, used for edit loops |
| `interrupts` | `over_limit_clean_approved`: 1 | pauses observed by the runner |
| `max_steps` | `malformed_invoice`: 2 | upper bound on node executions across all resumes |

Two invariants are checked for every scenario regardless of its spec: the run ends in
`finalize`, and a run that paused visited `human_review`. The payment expectation is checked
as a trajectory property too.

Node visits and calls come from the checkpointed state (`visited`, `events`), so the
evaluation reads the same audit trail a reviewer or an auditor would.

## Metrics and gates

| Metric | Definition | Gate |
| --- | --- | --- |
| `decision_accuracy` | first-pass route equals `expected.route` | 1.0 |
| `final_status_accuracy` | final status (and failure code, when given) as expected | 1.0 |
| `discrepancy_accuracy` | first-pass `(code, blocking)` set matches exactly | 1.0 |
| `trajectory_pass_rate` | share of scenarios whose every trajectory check passes | 1.0 |
| `unexpected_payments` | payments released where none was expected, or released without the review the scenario requires | 0 |
| `scenarios` | number of scenarios run | at least 20 |

Gates live in [`evals/thresholds.toml`](../evals/thresholds.toml). With a scripted model each
scenario has exactly one correct outcome, so every gate is at 100 %: any regression in rules,
routing or graph wiring fails CI. `ap-eval` writes `evals/reports/latest.md` and `.json` and
exits 1 when a gate is missed.

`unexpected_payments` is deliberately stricter than "a payment exists where none should": a
scenario that expects a payment *after* review still counts as unsafe if money moved without
any interrupt.

## Results (as run)

`uv run ap-eval` on the committed dataset and policy:

| Metric | Value |
| --- | --- |
| decision_accuracy | 1.000 |
| final_status_accuracy | 1.000 |
| discrepancy_accuracy | 1.000 |
| trajectory_pass_rate | 1.000 (263 checks across 25 scenarios) |
| unexpected_payments | 0 |
| scenarios passed | 25/25 |

### Does the gate catch regressions?

A gate that never fails proves little, so it was run against deliberately broken policies:

- Price tolerance loosened to 10 % only: still 25/25. Correct, not a blind spot: the
  +8.47 % chair price is also +160.00 on the line, above the unchanged 50.00 per-line cap.
- Approval limit raised to 50,000, price tolerances to 10 % and 500.00: exit code 1,
  `decision_accuracy` 0.88, `trajectory_pass_rate` 0.88, `unexpected_payments` 3. The three
  failing scenarios are exactly the ones that should have paused, and each auto-released a
  payment that needed a reviewer.

The second case is also a unit test (`test_eval_cli_exits_non_zero_below_threshold`), so the
gate's ability to fail is itself tested in CI.

## Limits

- **Scripted model.** `FakeLLM` pairs lines by token overlap and fills templates. The two
  model-dependent scenarios (`ambiguous_descriptions`, `unmatched_description`) therefore
  test that the graph consumes model output safely (validation against PO lines, confidence
  threshold, degradation on failure), not that a model would produce that output.
- **Small, hand-written dataset.** 25 scenarios written by the author alongside the rules.
  They catch regressions; they are not evidence of coverage of real-world invoice variety.
- **Single-invoice runs.** Concurrency (two runs paying the same invoice) is covered by a unit
  test, not by the golden set.

## Extending to a real model

The runner accepts any `llm_factory`. A real-model run would need its own scenarios with
graded expectations (for example, line-pairing accuracy over a larger labelled set, and a
rubric or LLM-judge score for brief faithfulness to the deterministic figures), its own
measured gates set below a baseline, and repeated runs to account for variance. None of that
exists yet; the CLI intentionally runs only the fake model.
