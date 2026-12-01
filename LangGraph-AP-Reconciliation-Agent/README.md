# LangGraph AP Reconciliation Agent

An accounts-payable agent that reconciles supplier invoices against purchase orders and
goods receipts (three-way match), pays what matches, and stops for a human when anything
does not. It is built on LangGraph with a typed state, a SQLite checkpointer so a paused
run survives a restart, interrupts for human review, idempotent side effects, Langfuse
tracing, and an evaluation suite that scores both decisions and trajectories and gates CI.

> **Portfolio project.** This is a reference implementation, not a product. It has not been
> deployed, has not processed real invoices and has no users. All suppliers, purchase
> orders, VAT ids and amounts are synthetic. Everything runs offline with a deterministic
> fake model; the real-model and Langfuse paths are implemented against the current APIs
> but were not run against live services (see [What is and is not verified](#what-is-and-is-not-verified)).

## The problem

Before an AP clerk releases a payment, the invoice has to agree with what was ordered (the
purchase order) and with what actually arrived (the goods receipt): same supplier, quantities
not above what was received and not yet billed, unit prices within tolerance, arithmetic
that adds up, and not an invoice that was already paid under a slightly different number.
Most invoices match and should be paid without anyone looking at them. The rest need a
person, together with a clear explanation of what is wrong and a draft query to the supplier.

A general-purpose LLM agent is the wrong tool for the arithmetic and the wrong place for the
approval decision: amounts must be exact, tolerance rules belong to finance, and "the model
decided to pay" is not an acceptable audit trail. A plain rules engine, on the other hand,
does nothing useful with an invoice line that reads "Docking station USB-C 12 port" instead
of SKU `DOCK-12`, and leaves the reviewer to work out the explanation alone.

This project splits the work accordingly:

- **Deterministic code** does the matching, the tolerance checks, duplicate detection and
  every routing decision, with tolerances read from a config file.
- **The model** is used only where judgement is real: pairing invoice lines that have no
  usable SKU with PO lines, and writing a reviewer brief with a draft supplier query. Its
  output is structured, validated, and can never approve anything on its own.
- **LangGraph** provides the durable, inspectable workflow: explicit nodes, a checkpoint after
  every step, and an interrupt that waits for a reviewer for as long as it takes.

## Architecture

```mermaid
flowchart TD
    START([start]) --> ingest[ingest<br/>parse and normalise]
    ingest --> resolve[resolve_supplier<br/>tool: get_supplier_by_vat]
    resolve --> dup[check_duplicate<br/>tool: find_registered_invoices]
    dup -->|exact duplicate of an<br/>approved invoice| reject[reject_invoice<br/>side effect: record rejection]
    dup --> fetch[fetch_documents<br/>tools: PO, receipts,<br/>invoiced quantities]
    fetch -->|PO found| pair[pair_lines<br/>SKU / reference, else LLM]
    fetch -->|no PO| match
    pair --> match[match<br/>three-way match rules]
    match -->|blocking discrepancy| explain[explain<br/>LLM: reviewer brief]
    match -->|clean, total above<br/>approval limit| review
    match -->|clean, within limit| pay[release_payment<br/>side effect: queue payment]
    explain --> review{{human_review<br/>interrupt}}
    review -->|approve| pay
    review -->|reject| reject
    review -->|edit| fetch
    pay --> final[finalize]
    reject --> final
    final --> END([end])
```

Every node also routes to `finalize` when the run has failed (invalid invoice, step budget,
guard violation, unexpected error); those edges are left out of the diagram for readability.
The diagram matches `graph.get_graph()` of the compiled graph.

| Path | Responsibility |
| --- | --- |
| `src/ap_agent/graph/` | Typed state, node implementations, the node wrapper (budget, tracing, failure handling), routers, compilation |
| `src/ap_agent/matching.py` | Pure three-way match rules: arithmetic, documents, line pairing, price and quantity tolerances, duplicates |
| `src/ap_agent/normalize.py` | Extracted invoice JSON to a validated `Invoice` (amount and date parsing, document-number normalisation) |
| `src/ap_agent/repository.py` | SQLite stand-in for the ERP: master data, documents, idempotent payment and rejection side effects, run registry |
| `src/ap_agent/llm/` | Provider protocol, deterministic `FakeLLM`, OpenAI-compatible HTTP provider, the two task prompts and their schemas |
| `src/ap_agent/tracing.py` | Langfuse tracer (session per run, trace per invocation, nested node/tool/generation observations) or no-op |
| `src/ap_agent/service.py` | Start, inspect, resume; owns the checkpointer; per-run locking |
| `src/ap_agent/api.py`, `cli.py` | FastAPI surface and the `ap-agent` CLI with the end-to-end demo |
| `src/ap_agent/evaluation/` | Golden-set loader, runner with trajectory checks, gates, Markdown/JSON report, `ap-eval` CLI |
| `config/reconciliation.toml` | Tolerances, approval limit, step budget, review-round limit |
| `data/seed.json`, `data/sample_invoices/` | Synthetic suppliers, POs, receipts, one previously approved invoice; sample invoices |
| `evals/` | Golden scenarios and quality gates |

## State

The state is a `TypedDict` ([`graph/state.py`](src/ap_agent/graph/state.py)). Its values are
JSON (domain models dumped with `mode="json"`, money as decimal strings), so every checkpoint
is plain data that can be read straight out of the SQLite file.

| Key | Written by | Content |
| --- | --- | --- |
| `run_id`, `raw_invoice` | input | Thread id and the extracted invoice as received |
| `invoice` | `ingest`, `human_review` (edits) | Normalised invoice |
| `supplier` | `resolve_supplier` | Supplier master record, or `null` if the VAT id is unknown |
| `duplicate_of`, `suspected_duplicates` | `check_duplicate` | Exact duplicate of an approved invoice; same supplier, date and total under another number |
| `purchase_order`, `receipts`, `invoiced_quantities` | `fetch_documents` | PO, goods receipts, quantities already billed on approved invoices |
| `line_pairs` | `pair_lines` | Invoice line to PO line, with method (`sku`, `reference`, `llm`, `none`), confidence and rationale |
| `discrepancies` | `check_duplicate`, `match` | Code, blocking flag, message, expected/actual, variance amount |
| `review_reasons` | `match` | Blocking codes, plus `approval_limit` when the total is above the limit |
| `brief` | `explain` | Model-written summary, per-discrepancy notes, recommendation, supplier query draft |
| `review_rounds`, `review_history` | `human_review` | Rounds used; every decision with reviewer, action and comment (append-only) |
| `decision`, `decided_by` | `human_review`, side-effect nodes | `approve`/`reject`; `auto` or the reviewer |
| `payment`, `rejection` | `release_payment`, `reject_invoice` | The side-effect records |
| `status`, `failure` | any node | `running`, `approved`, `rejected`, `failed`; failure code, message and node |
| `steps`, `visited`, `events` | node wrapper | Step counter across resumes; node path and tool/LLM/side-effect calls (append-only) |

## Nodes

| Node | Does | External calls |
| --- | --- | --- |
| `ingest` | Parses and validates the extracted invoice; malformed input fails the run immediately | none |
| `resolve_supplier` | Looks up the supplier by VAT id | `get_supplier_by_vat` |
| `check_duplicate` | Exact duplicate (normalised number) of an approved invoice, or suspected duplicate | `find_registered_invoices` (skipped for unknown suppliers) |
| `fetch_documents` | PO, receipts and already-invoiced quantities | `get_purchase_order`, `get_goods_receipts`, `get_invoiced_quantities` |
| `pair_lines` | Pairs by explicit PO line reference, then SKU; asks the model only for the rest and accepts a proposal only if it names a real PO line with confidence at or above the configured minimum | LLM `classify_line`, per unpaired line |
| `match` | Arithmetic, document checks (supplier, blocked, PO open, currency, receipt present), price and quantity tolerances per line, aggregated per PO line | none |
| `explain` | Reviewer brief and supplier query draft from the deterministic findings | LLM `explain_discrepancies` |
| `human_review` | `interrupt()` with the review payload; applies the decision | none (pauses) |
| `release_payment` | Re-checks the approval guard, registers the invoice as approved and queues the payment, idempotently | side effect |
| `reject_invoice` | Records the rejection with the supplier query, idempotently | side effect |
| `finalize` | Ends the run; a run that reaches it without a decision is marked failed | none |

### Routing rules

All routing is deterministic ([`graph/builder.py`](src/ap_agent/graph/builder.py)):

1. A failed run goes to `finalize` from wherever it is.
2. An exact duplicate of an **approved** invoice is rejected without review: paying it twice
   is the risk, rejecting it is safe and reversible. A suspected duplicate goes to review.
3. Any blocking discrepancy goes to `explain`, then `human_review`.
4. A clean match whose gross total is above `auto_approve_limit` goes to `human_review`
   directly. No model call is made: there is nothing to explain.
5. A clean match within the limit is paid automatically.

A price variance within tolerance is recorded as a non-blocking discrepancy, so it stays
visible on the run without stopping it. Tolerance is "overcharge at most 2 % of the PO unit
price **and** at most 50.00 on the line"; undercharges are not discrepancies. Quantities are
checked per PO line against received minus already-invoiced, so split lines and partial
invoices are handled.

## Human in the loop and checkpointing

**Pausing.** `human_review` calls `interrupt(payload, response_schema=ReviewDecision)`. The
payload carries everything a reviewer needs: reasons, blocking discrepancies with expected
and actual figures, the model's brief and draft supplier query, the round number and the
allowed actions. Runs paused this way are listed by `GET /v1/reviews`.

**Resuming.** A reviewer answers with `approve`, `reject` or `edit` (corrected quantities or
unit prices per line, a PO line assignment, or a PO number). The service resumes the thread
with `Command(resume=...)`. LangGraph validates the value against `ReviewDecision`; an
invalid value raises and leaves the interrupt pending, so it can be answered again. The node
wrapper deliberately re-raises that error (`is_invalid_resume`) instead of turning it into a
failed run. An `edit` re-enters at `fetch_documents`, so the corrected invoice goes through
exactly the same pairing and matching rules as the original.

**Durability.** The graph is compiled with `SqliteSaver` and invoked with
`durability="sync"`, so each step's checkpoint is on disk before the next step starts. A
paused run is just a thread id in the checkpoint database. After a restart, a new process
builds the graph against the same file and resumes by thread id; there is no in-memory
state to lose. The test `test_pause_survives_restart_and_resumes_from_disk` does exactly
this: it pauses a run, closes everything, rebuilds the graph from the SQLite files without
the service layer, inspects the pending interrupt and resumes it to a paid invoice.

**Idempotent side effects.** On resume LangGraph re-executes the interrupted node from the
top, and a crash between a side effect and its checkpoint would re-execute that node too.
So:

- `human_review` has no side effects before `interrupt()`;
- payments and rejections are keyed (`pay:<run_id>`, `reject:<run_id>`) and written in one
  transaction that returns the existing record if the key is already present;
- a partial unique index on approved `(supplier, normalised invoice number)` stops two
  different runs from paying the same invoice, even if both were approved by reviewers
  (`test_same_invoice_in_two_runs_is_paid_once`).

**Payment guard.** `release_payment` re-checks the rules regardless of how it was reached: no
automatic release above the approval limit or with a blocking discrepancy, and no payment to
an unknown or blocked supplier even if a reviewer approved it.

**Bounded loops.** The `steps` counter lives in the checkpointed state and is enforced by the
node wrapper, so the budget (`max_steps`, default 30) spans all resumes of a run. LangGraph's
`recursion_limit` restarts with every invocation and is kept only as a backstop. Edit rounds
are limited separately (`max_review_rounds`, default 3); after that the run is escalated as
failed rather than looping.

### Failure states

| Code | Raised when |
| --- | --- |
| `invalid_invoice` | Extracted invoice cannot be parsed (missing fields, non-numeric amounts, bad dates) |
| `step_budget_exceeded` | More node executions than `max_steps` across the run |
| `review_limit_exceeded` | A further edit after `max_review_rounds` rounds |
| `approval_required` | Automatic payment release attempted where a human approval is required |
| `supplier_not_payable` | Approval of an invoice from an unknown or blocked supplier |
| `duplicate_payment_blocked` | Another run already approved this supplier invoice number |
| `invalid_edit` | An edit refers to a line the invoice does not have |
| `internal_error` | Any unexpected exception in a node (logged with traceback; the run ends cleanly) |
| `recursion_limit` | LangGraph's backstop fired (not expected while the step budget is lower) |

## Where the model is used, and where it is not

| Task | Model | Guarded by |
| --- | --- | --- |
| Pair an invoice line without SKU/reference to a PO line | `classify_line` -> `LineClassification(po_line_no, confidence, rationale)` | Must name an existing PO line, confidence >= `description_min_confidence`; the pairing then goes through the same price and quantity rules |
| Explain blocking discrepancies, recommend an action, draft the supplier query | `explain_discrepancies` -> `ReviewBrief` | Advisory only: shown to the reviewer next to the deterministic figures, never used for routing |
| Arithmetic, tolerances, duplicates, supplier and PO checks, routing, payment release | none | Deterministic code and the policy file |

Supplier-provided text is escaped and wrapped in tags in the prompts and declared as data.
The stronger protection is structural: nothing a model returns can approve an invoice.

If the provider fails, the run degrades towards review, never towards payment: an unpaired
line becomes a blocking `unmatched_line`, and a missing brief just means the reviewer sees
the deterministic findings without the prose (`test_llm_outage_degrades_to_human_review`).

The provider interface is one method, `generate(request, schema) -> Generation[T]`.
`FakeLLM` answers from structured facts in the request (token overlap for pairing,
templates for briefs). `OpenAICompatibleLLM` calls `/chat/completions` with a JSON-schema
`response_format` over plain httpx and validates the answer with Pydantic.

## Tracing and logs

With `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` set, every invocation (start or
resume) becomes a Langfuse trace with an `agent` root observation, all traces of a run share
the run id as Langfuse **session**, and inside a trace there is one span per node with nested
`tool` observations for repository calls and side effects and `generation` observations for
model calls (model name, input messages, structured output, token usage when the provider
reports it). A run that paused overnight and resumed after a restart is therefore one
session with two traces. Without the keys, a no-op tracer is used and Langfuse is never
contacted.

Logs are one JSON object per line (`LOG_FORMAT=json`), with `run_id`, `node`, `step`,
`duration_ms`, tool and task names, and status transitions.

## Evaluation

The golden set ([`evals/golden.jsonl`](evals/golden.jsonl)) has 25 synthetic scenarios: clean
and partial matches; price variance within tolerance, at the exact boundary, beyond it, and
within the percentage but over the per-line cap; short receipt (rejected, and fixed by a
reviewer edit); no receipt; exact and suspected duplicates; missing PO (fixed by an edit), PO
not found, closed PO, currency mismatch; wrong, unknown and blocked suppliers; a reviewer
approving an unknown supplier; model-paired and unpairable descriptions; arithmetic error;
malformed extraction; and a reviewer who keeps editing until the round limit.

Each scenario specifies the expected first-pass decision (`auto_approve`, `auto_reject`,
`human_review`, `failed`), the expected final status after scripted reviewer decisions, the
exact set of discrepancies, whether a payment must exist, and trajectory properties: nodes
that must or must not be visited, tool/model/side-effect calls that must or must not happen,
exact visit counts for edit loops, the number of interrupts, and a step bound.

`ap-eval` runs every scenario through the real graph with a fresh database and checkpoint
store, and gates on [`evals/thresholds.toml`](evals/thresholds.toml), exiting 1 when a gate is
missed. Results from the run recorded for this README:

| Metric | Value | Gate |
| --- | --- | --- |
| decision_accuracy | 1.000 | >= 1.0 |
| final_status_accuracy | 1.000 | >= 1.0 |
| discrepancy_accuracy | 1.000 | >= 1.0 |
| trajectory_pass_rate | 1.000 (263 checks) | >= 1.0 |
| unexpected_payments | 0 | <= 0 |
| scenarios passed | 25/25 | at least 20 scenarios |

**These numbers come from the scripted fake model.** They show that the graph, the rules,
the routing, the interrupts and the payment guards behave as specified on these scenarios.
They say nothing about the quality of a real model on real invoices. With a policy
deliberately loosened (approval limit 50,000, tolerances 10 % / 500.00) the same run fails
with exit code 1, `decision_accuracy` 0.88 and 3 unsafe payments, which is the point of
gating on it. Details, metric definitions and limits are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## Design decisions

- **The graph decides, the model advises.** There is no tool-calling loop in which the model
  picks the next tool. The workflow is fixed by AP control requirements, so it is encoded as
  graph edges; tools are called by nodes, which makes the trajectory predictable enough to
  test as a specification.
- **Rules and tolerances in a reviewed file.** `config/reconciliation.toml` is the only place
  numbers like 2 % or 10,000 live. Changing it is a diff that CI evaluates.
- **JSON-only state.** No Pydantic objects or pickles in checkpoints: they stay readable,
  independent of class paths, and compatible with LangGraph's strict deserialisation mode.
- **Synchronous durability.** `durability="sync"` costs a write per step and buys a simple
  guarantee: what the API returned is on disk.
- **Step budget in state.** `recursion_limit` is per invocation; a run that is resumed five
  times would get five budgets. The counter in state does not reset.
- **Edits re-run the rules.** A reviewer edit does not patch discrepancies; it changes the
  invoice and the graph fetches, pairs and matches again. A corrected invoice that is then
  clean and within the limit is paid automatically, with the edit recorded in
  `review_history`. Requiring a second approval after every edit is a one-line routing change
  if a policy demands it.
- **Explicit Langfuse spans instead of the LangChain callback handler.** The handler
  (`langfuse.langchain.CallbackHandler`) would trace nodes automatically, but model calls
  here do not go through LangChain models, and its link between an interrupted trace and its
  resume is kept in process memory, so it would not survive the restart this project is
  built around. Explicit spans nest tool and generation observations under the node that
  made them, and the session id ties a run's traces together across processes.
- **Plain HTTP for the real provider.** One endpoint, JSON-schema output, Pydantic
  validation; no SDK version to track, and it works with any OpenAI-compatible server.
- **Two SQLite files.** Business data and checkpoints are separate, so the checkpointer can be
  swapped (for example for LangGraph's Postgres saver) without touching the ERP side.

## Running locally

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). No API keys are needed.

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
uv run ap-eval                      # golden set; writes evals/reports/latest.md and .json
uv run ap-agent demo                # end-to-end walkthrough, resets var/demo
```

The demo auto-approves an invoice within tolerance, pauses one with an 8.5 % price variance,
closes the service and opens a new one on the same SQLite files (a simulated restart),
resumes the paused run with an approval, and finally auto-rejects the same invoice
resubmitted as `bl/2026/0102`. Abridged output:

```text
== 2. Unit price 8.5 % above PO: expected pause for human review ==
  status    awaiting_review
  path      ingest > resolve_supplier > check_duplicate > fetch_documents > pair_lines > match > explain  [7 steps]
  BLOCKING  price_variance: Line 1: unit price 205.00 vs PO 189.00 (+8.47 %, 160.00 on the line); beyond tolerance.
  REVIEW    reasons: price_variance
== 3. Process restart: new service, same SQLite files ==
  pending reviews after restart: ['demo-2']
== 4. Reviewer approves; graph resumes from the on-disk checkpoint ==
  status    approved (by demo.reviewer)
  payment   4980.00 EUR queued, approved by demo.reviewer
== 5. Same invoice resubmitted as 'bl/2026/0102': expected duplicate rejection ==
  status    rejected (by auto)
  path      ingest > resolve_supplier > check_duplicate > reject_invoice > finalize  [5 steps]
```

The CLI also works step by step against `var/` (or `AP_DATA_DIR`):

```bash
uv run ap-agent start data/sample_invoices/short_receipt.json --run-id inv-1
uv run ap-agent pending
uv run ap-agent review inv-1 --action edit --reviewer jane \
  --edits '{"lines": [{"invoice_line": 1, "quantity": "8"}]}'
uv run ap-agent status inv-1
```

And over HTTP:

```bash
uv run uvicorn ap_agent.api:create_app --factory --port 8000

curl -s localhost:8000/v1/reconciliations -H 'content-type: application/json' \
  -d "{\"run_id\": \"inv-2\", \"invoice\": $(cat data/sample_invoices/price_variance.json)}"
curl -s localhost:8000/v1/reviews
curl -s localhost:8000/v1/reconciliations/inv-2/review -H 'content-type: application/json' \
  -d '{"action": "approve", "reviewer": "jane", "comment": "price increase confirmed"}'
curl -s localhost:8000/v1/reconciliations/inv-2
```

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/reconciliations` | Start a run (`201`; `409` if the run id exists) |
| `GET /v1/reconciliations/{run_id}` | Status, path, discrepancies, pending review payload, payment or rejection |
| `GET /v1/reviews` | Runs waiting for a reviewer |
| `POST /v1/reconciliations/{run_id}/review` | Approve, reject or edit and resume (`409` if not paused, `422` for invalid decisions) |
| `GET /healthz` | Liveness |

To use a real model, set `LLM_PROVIDER=openai`, `LLM_API_KEY` and optionally `LLM_BASE_URL`
and `LLM_MODEL`. To trace, set the `LANGFUSE_*` variables. See [`.env.example`](.env.example).

## Continuous integration

[`.ci/workflow.yml`](.ci/workflow.yml) is written to run from the monorepo root (paths filter
and `working-directory` set to this folder). It installs the locked dependency set and runs
Ruff (lint and format check), strict mypy, pytest and the `ap-eval` gate, uploads the
evaluation report, and builds the container image in a separate job. None of it needs
credentials.

## Limitations

- **Single process.** SQLite and the in-process per-run lock serialise work inside one
  process. Several replicas would need a server database, a Postgres checkpointer and a
  row-level lock or queue per run.
- **No extraction.** Input is an already-extracted invoice JSON; OCR or e-invoice parsing is
  out of scope.
- **Simplified AP domain.** One currency per document and no FX, no tax validation beyond
  arithmetic, no credit notes as documents, no service entry sheets distinct from goods
  receipts, no partial payments or payment terms.
- **No authentication** on the API, and `reviewer` is a free-text field. A real deployment
  needs identity, segregation of duties (the reviewer must not be the requester) and
  approval limits per reviewer.
- **Model quality is unmeasured.** See [Evaluation](#evaluation).

## What is and is not verified

Run on Windows 11 with Python 3.12.13 and uv 0.11.13, with LangGraph 1.2.25,
langgraph-checkpoint 4.3.2, langgraph-checkpoint-sqlite 3.1.3, Langfuse 5.2.0,
langchain-core 1.8.5, FastAPI 0.165.0 and Pydantic 2.14.4 (all locked in `uv.lock`).

Verified by running:

- `uv run ruff check .` and `uv run ruff format --check .`: clean.
- `uv run mypy` (strict, `src` and `tests`, 34 files): no issues.
- `uv run pytest`: 67 tests passed. They include pausing at the interrupt, closing
  everything, rebuilding the graph from the on-disk SQLite checkpoint and resuming; restart
  through the service; idempotent payment release on re-execution; one payment when two runs
  approve the same invoice; the payment guard; step budget across resumes; review-round
  limit; invalid resume values leaving the interrupt pending; LLM outage degrading to
  review; the HTTP API; the OpenAI-compatible provider against a mocked HTTP transport; and
  the Langfuse integration with spans captured by an in-memory OpenTelemetry exporter
  (span names, observation types, nesting, session id, one trace per invocation).
- `uv run ap-eval`: 25/25 scenarios, all gates passed, exit code 0. With a deliberately
  loosened policy: exit code 1 (also covered by a test).
- `uv run ap-agent demo`: ran end to end with the output shown above, including the simulated
  restart between pause and resume.
- The API under a real `uvicorn` process, exercised with `curl`: start (paused), list
  reviews, edit-and-resume to an approved payment, `409` on a second review, `404` for an
  unknown run, JSON logs on stdout.

- The GitHub Actions workflow passed on the first push, on Ubuntu: lint, format check, mypy,
  pytest and the `ap-eval` gate in one job, and the container image build in the other.

Not verified:

- **Docker image at runtime**: the image is built by CI but was never started; there is no
  Docker on the development machine.
- **Live Langfuse**: no traces were sent to a Langfuse server. The tests check the spans the
  SDK produces, not that a server ingests and displays them as described.
- **Real LLM provider**: never called against a live endpoint. Prompt quality, structured
  output compliance and the model's line-pairing accuracy are unknown.
- **Load, concurrency across processes, and long-running operation**: not tested.
