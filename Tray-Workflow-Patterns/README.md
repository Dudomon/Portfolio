# Tray Workflow Patterns

Nine [Tray.ai](https://tray.ai) workflows for a fictional company, Acme Supply, that turn
purchase-order emails into orders with an LLM in the middle. They are importable workflow
exports plus the JavaScript of every script step as tested files: webhook security, a token
lifecycle, one shared HTTP hop with bounded retry, reconciliation of uncertain writes, a
durable queue with a one-at-a-time worker, a validated and grounded LLM extraction
pipeline, and a single error-record builder.

> **Portfolio project.** Acme Supply, its suppliers, emails, models and APIs are invented.
> Nothing here talks to a real service: the "external" identity, LLM, reference-data and
> order APIs are a mock workflow in the same Tray project, so the whole thing runs in one
> workspace with no credentials. See
> [What is and is not verified](#what-is-and-is-not-verified) for exactly what was run.

## The problem

An integration that reads emails, asks a model for structured data and writes orders to
another system fails in ordinary ways long before it fails in interesting ones:

- the model returns JSON wrapped in prose, or quietly "fixes" a supplier name, a unit or a
  date that the email never said;
- a value is valid JSON but not a value the destination accepts ("pcs." is not `EA`);
- the order API times out after it created the order, and a naive retry creates it twice;
- every workflow implements its own retries and its own alert, so one outage produces five
  differently worded alerts and nobody knows which call to replay;
- a token is fetched per run, or used one second after it expired;
- the same email arrives twice while the first copy is still being processed;
- a model is retired by the provider and every run starts failing with a 410.

These workflows are the patterns I use against those failures, rebuilt for a fictional
domain. Each pattern section below says what it does, why it is built that way, and what it
deliberately does not handle.

## Architecture

```mermaid
flowchart LR
    SENDER([Email gateway<br/>webhook sender])
    OPERATOR([Operator])

    subgraph Project["Tray project: Acme Supply demo"]
        INTAKE["03 Intake - Webhook Listener<br/>webhook + reply"]
        SUP["07 Queue - Supervisor<br/>manual run"]
        WORKER["04 Extraction - LLM With<br/>Validation And Replay<br/>callable worker"]
        ORDERS["09 Orders - Create With<br/>Reconciliation<br/>callable"]
        REPLAY["08 Queue - Replay Unit<br/>webhook + reply"]
        AUTH["02 Auth - Token Lifecycle<br/>scheduled 45 min"]
        HOP["06 Shared - HTTP Request<br/>With Retry<br/>callable"]
        OPS["05 Ops - Error Handler<br/>And Alert<br/>callable"]
        MOCK["01 Mock Provider API<br/>webhook + reply"]

        QUEUE[("Project storage<br/>queue units + index + lease")]
        TOKEN[("Project storage<br/>token record")]
        LOG[("Project storage error log<br/>Account fallback log")]
        STATE[("Project storage<br/>mock orders + fault counters")]
    end

    SENDER -- "x-csrf-token + x-acme-intake-secret" --> INTAKE
    INTAKE -- "stage (upsert)" --> QUEUE
    INTAKE -- "email.bounced" --> OPS
    SUP -- "lease, snapshot, claim, finalize" --> QUEUE
    SUP -- "one unit at a time" --> WORKER
    WORKER -- "reference.list, llm.extract (x2 max)" --> HOP
    WORKER -- "validated order" --> ORDERS
    ORDERS -- "lookup, create, lookup" --> HOP
    AUTH -- "auth.login" --> HOP
    AUTH --> TOKEN
    HOP -. reads .-> TOKEN
    HOP -- "HTTP POST, the only HTTP step" --> MOCK
    MOCK --> STATE
    OPERATOR -- "replay request" --> REPLAY
    REPLAY --> QUEUE
    WORKER & ORDERS & HOP & AUTH -- "error contract" --> OPS
    OPS --> LOG
```

| Path | Responsibility |
| --- | --- |
| `exports/` | Nine Tray workflow exports (`export_type: workflow`), generated, one per canvas |
| `scripts/<workflow>/script-N__*.js` | Every script-step body, byte-identical to what the export embeds |
| `generator/` | The editable source: connector builders, workflow definitions, Config Data keys; `build.js` writes `exports/` |
| `tests/` | `node --test` suites: unit tests per script, an offline wiring simulation, the evaluation set, export/script sync checks |
| `fixtures/webhook/` | Synthetic webhook payloads (valid, invalid, wrong/missing secret, bounce, fault scenarios) |
| `fixtures/eval/` | Offline evaluation set for the AI pipeline: document, recorded model answer, expected outcome |
| `tools/send-fixture.js` | Sends one fixture to a deployed intake webhook (reads URL and secrets from environment variables) |
| `live-ids.example.json` | Template for the workspace and workflow IDs that only exist after the canvases are created |

### Workflows and triggers

| # | Workflow | Trigger | Why this trigger |
| --- | --- | --- | --- |
| 1 | `[DEMO] Mock Provider API` | Webhook, await response (`webhook_with_response`), CSRF token from Config Data | Callers need a real HTTP status and body, so the mock must answer synchronously |
| 2 | `[DEMO] Auth - Token Lifecycle` | Scheduled, every 45 minutes (`scheduled/simple`) | The token lives 60 minutes; refreshing on a schedule means no reader ever logs in, and a failed refresh is visible before the token runs out |
| 3 | `[DEMO] Intake - Webhook Listener` | Webhook, await response, CSRF token | The sender must learn 202/400/401/503 from this request, not from a later callback |
| 4 | `[DEMO] Extraction - LLM With Validation And Replay` | Callable, trigger and respond | The supervisor needs the worker's result to finalize the unit |
| 5 | `[DEMO] Ops - Error Handler And Alert` | Callable, trigger and respond | Callers learn which sink holds their record |
| 6 | `[DEMO] Shared - HTTP Request With Retry` | Callable, trigger and respond | Every caller waits for one response contract |
| 7 | `[DEMO] Queue - Supervisor` | Manual | A demo should be run on purpose; switching it to a schedule is a trigger change only |
| 8 | `[DEMO] Queue - Replay Unit` | Webhook, await response, CSRF token | An operator action from outside Tray with an immediate 200/409 answer |
| 9 | `[DEMO] Orders - Create With Reconciliation` | Callable, trigger and respond | The worker needs the order outcome in the same run |

Workflow-to-workflow calls use synchronous callables (`call-workflow` /
`fire_and_wait_for_response` paired with `callable-workflow-response`) because every hop
here needs the callee's answer and none of them should be a public URL. The two places
where an outside system calls in (intake, replay) are protected webhooks.

## Patterns

### 1. A mock provider with failures on demand (workflow 1)

**What it does.** One webhook answers every "external" call: `auth.login`, `llm.extract`,
`reference.list`, `orders.create` and `orders.lookup`. A `fault` field in the request asks
for a specific failure:

| Action | Faults | Effect |
| --- | --- | --- |
| `llm.extract` | `server_error_once`, `delay`, `malformed` | 503 then success; reply after `mock_delay_seconds`; HTML body with status 200 |
| `reference.list` | `server_error_once` | 503 then success |
| `orders.create` | `rate_limited_once`, `server_error`, `delay`, `lost_response`, `malformed`, `reject` | 429 then 201; 503 without writing; **writes, then** waits past the caller's timeout; **writes, then** answers 502; **writes, then** answers HTML; 422 |
| `orders.lookup` | `server_error` | 503 every time |

The model is simulated deterministically: it reads the labelled lines of the email embedded
in the prompt. With `behavior: needs_repair` the first answer "improves" the supplier name
and wraps the JSON in prose; an answer to a prompt that carries the validator's errors is
faithful. Model names have a lifecycle: `acme-extract-v2` is active, `-v1` answers with a
deprecation warning, `-v0` returns 410 with the provider's retirement message.

**Why this way.** The retry, reconciliation and queue patterns can only be shown with
failures you can trigger on purpose and repeat. `orders.create` is deliberately **not
idempotent** (every successful call makes a new order), and "once" faults are counted per
request key in Project storage, so a retry really does behave differently from the first
call. The demo controls arrive in the email payload (`data.test_controls`), are whitelisted
by the intake, and travel with the queue unit.

**Not handled.** It is a test double, not a contract test of a real API: concurrent
requests can race on the stored state, and nothing checks that a real provider would
accept these payloads.

### 2. Token lifecycle with absolute expiry (workflow 2)

**What it does.** Every 45 minutes it logs in through the shared HTTP hop, computes
`expires_at = now + expires_in` and `usable_until = expires_at - token_refresh_margin_seconds`
in a script, and stores the record in Project storage. The shared HTTP hop reads that record
and refuses to send (`auth_unavailable`) when it is missing or past `usable_until`.

**Why this way.** Absolute instants mean a reader never needs to know when the login
happened. The margin keeps a token from being used in its last seconds. Readers never log
in, so there is one place to look when authentication breaks, and the storage read
documents its writer ("Auth Handler").

**Not handled.** No refresh token or forced re-login on a 401; a token revoked early stays in
use until the next scheduled refresh. The token value is in Project storage and in the
script's output in the execution log; acceptable for a mock token, not for a real one.

### 3. Secured intake with a stable reply (workflow 3)

**What it does.** Two layers: Tray's webhook CSRF token (`intake_csrf_token`) rejects
requests at the platform, and a script compares `x-acme-intake-secret` with
`intake_shared_secret` in constant time. A blank configured secret fails closed with 503.
The payload is validated (identifier format, supported event type, ISO timestamp with zone,
sender address, body length) and every reply, whatever the outcome, has the same keys:
`status, code, message, event_id, correlation_id, unit_id, errors`.

`email.received` is staged as a queue unit **before** the 202 is sent, so 202 means
"durably accepted". `email.bounced` becomes a warning record. The correlation ID is the
sender's `x-correlation-id` when well formed, otherwise derived from the event ID.

**Why this way.** The platform token stops anonymous traffic before a task is spent; the
application secret gives a meaningful 401 and can be rotated per sender. A stable reply body
lets the sender branch on `code` instead of parsing messages.

**Not handled.** No signature over the body or replay window (a captured request can be
re-sent; staging makes that harmless for `email.received`). No rate limiting.

### 4. One shared HTTP hop with bounded retry (workflow 6)

**What it does.** It is the only workflow with an HTTP step. Callers send
`{operation, body, idempotent, requires_token, context}` and always get back one contract:

```json
{ "ok": false, "operation": "orders.create", "status_code": 502, "body": {},
  "classification": "server_error", "uncertain": true, "attempts": 1,
  "provider_message": "Upstream connection closed before the response was sent.",
  "failure_reported": false, "message": "orders.create failed with HTTP 502. ..." }
```

Retry policy, fixed attempts and delay from Config Data:

| Received / failure | Idempotent request | Non-idempotent request (write) |
| --- | --- | --- |
| 2xx JSON | success | success |
| 429 | retry | retry (the provider did not act) |
| connection refused | retry | retry (nothing was delivered) |
| 5xx, timeout | retry | **no retry, `uncertain: true`** |
| 2xx but unreadable body | `malformed_response`, no retry | `uncertain: true` |
| 401/403, other 4xx | no retry | no retry |

The HTTP step accepts statuses 100-599, so a received error is data for the classifier,
and uses manual error handling so timeouts and refused connections reach the same
classifier on the error path. The loop is a `loop_forever` bounded by `http_max_attempts`
with a `break` on each path. The classifier outputs persist between iterations, so the final
step picks the attempt with the highest number.

**Failure ownership.** A definitive failure (or a refusal) is recorded once, here, and the
contract says `failure_reported: true`; callers never record it again. An uncertain write is
**not** recorded here: the caller owns reconciliation and records its outcome, once.

**Not handled.** No backoff growth or jitter, no circuit breaker, no `Retry-After`
handling; one provider only (the mock URL comes from Config Data).

### 5. Uncertain-write reconciliation (workflow 9)

**What it does.** Find-before-create first: a read-only `orders.lookup` by the unit's stable
external reference. One exact match means `already_exists`; a mismatch or several matches
mean `conflict` (stop, record, do not replay); a failed lookup means nothing is created.
Otherwise one non-idempotent `orders.create`. If the hop returns `uncertain`, the workflow
waits, looks the order up again and compares fields **exactly** (no trimming, rounding or
case folding):

| Lookup result | Outcome | Record |
| --- | --- | --- |
| exactly one order, identical fields | `confirmed_created` | none |
| no order | `confirmed_absent`: safe to retry | one record |
| lookup failed, several orders, or different fields | `still_unknown` | one record ending "Do not replay before checking the destination." |

**Why this way.** A timeout or a 5xx after a write is not evidence that the write failed.
Retrying it blindly is how duplicates happen; giving up silently is how orders get lost.
The three outcomes say exactly what is known.

**Not handled.** One reconciliation attempt after a fixed 10-second wait; a provider that
takes longer to make the order visible yields `still_unknown` (safe, but manual).

### 6. Durable queue with a one-at-a-time worker (workflows 3, 7, 8)

**What it does.**

- **Staging (intake).** Each email becomes a unit `acme_queue_unit_<unit_id>` in Project
  storage with a status/claim column (`status`, `claim_id`, `claimed_at`, `attempts`,
  `history`). Upsert rules: new unit is created and appended to the index; a still-`staged`
  unit takes the newer payload; `in_progress`, `done`, `failed_*` and `needs_review` units
  are never overwritten.
- **Supervisor.** Takes a lease (one supervisor at a time), takes an immutable snapshot of
  the index, then per unit: claim (`staged` -> `in_progress`), call the worker, re-read the
  unit, finalize. Finalize is idempotent: it writes only while this run owns the claim, and
  it trusts the worker's result only if it echoes the unit and claim IDs (a crashed worker is
  an unknown outcome, not a success).
- **Stop the batch.** After `needs_review` (unknown or conflicting order) or a systemic
  failure (auth, environment, retired model, provider down), the loop breaks; the remaining
  snapshot units stay `staged` for the next run.
- **Replay (operator webhook).** Resets a unit to `staged` from `failed_retryable`,
  `failed_permanent` or a stale claim; `needs_review` requires
  `operator_confirmed_checked: true`; `done` is refused. Replay is safe by construction:
  the worker always finds before it creates, with the same external reference.

| Worker status | Unit status | Stops batch |
| --- | --- | --- |
| `order_created`, `already_exists`, `confirmed_created` | `done` | no |
| `confirmed_absent` | `failed_retryable` | no |
| `invalid_data`, `order_rejected` | `failed_permanent` | no |
| `provider_failed`, `lookup_failed`, `auth_unavailable`, `environment_mismatch`, `model_retired`, `technical_failure` | `failed_retryable` | yes |
| `still_unknown`, `conflict`, no trustworthy result | `needs_review` | yes |

**Why Project storage.** Tray Data Tables would be the natural home for a queue with a
status column, but no reference export I could check showed a Data Table step, and I did not
want to invent a connector shape. Project storage `get`/`set`/`append_to_list` are shapes I
could confirm, so each unit is its own key and the index is an append-only list.

**Not handled.** Storage has no compare-and-set: two writers touching the same unit in the
same second (intake re-staging while the supervisor claims) can lose one write, and two
supervisors starting at the same instant can both take the lease. The index is never pruned,
so every run re-reads finalized units. A production version would use a table with
conditional updates.

### 7. The AI pipeline: extraction, grounding, mapping, enrichment, self-repair (workflow 4)

**What it does,** in fixed stages, each one a separate step:

1. **Copy-only extraction.** The prompt asks for each field as `{value, source}`, values
   copied exactly, `source` the full document line, `null` for anything absent, JSON only.
   The model never converts, completes or normalizes anything.
2. **Deterministic validation after the model** (`script-2__validate-and-ground.js`):
   - **Grounding.** Each `source` must occur in the document and each `value` must occur,
     on word boundaries, inside its `source`. A value the model "improved"
     ("Northwind Fasteners Inc." for "Northwind Fasteners") is rejected, never kept.
   - **Conversion by code.** PO number, quantity (`1,200`), price (`$0.12`) and date
     (`15 Jan 2027`, `January 20, 2027`, ISO) are parsed by code; `03/04/2027` is rejected as
     ambiguous instead of guessed.
   - **Enum mapping.** Units, currencies and ship-to sites are normalized (case,
     punctuation, spacing) and looked up as a **whole string** in a mapping table, and the
     resulting code must be in the destination's own list, fetched from `reference.list`.
     `Litres` maps to `L` and is still rejected because the destination has no `L`;
     `bundles of 7` is rejected with its original text.
3. **Bounded self-repair.** If attempt 1 has data errors, exactly one replay is sent with
   the validator's errors appended to the prompt. The same validator runs again; attempt 2
   never plans another repair. The two calls are separate steps, not a loop, so there is no
   stale-iteration state and the bound is visible on the canvas.
4. **Rule-driven enrichment** (`script-4__enrich-and-recheck.js`), separate from the model:
   the sender's customer profile applies fallbacks (only empty fields), then a derived
   delivery date (received + lead days), then overrides (always win, logged with before and
   after). Code then re-checks the whole order: supplier matches the profile, every code is
   in the destination's lists, the date is real and not in the past, totals add up.
5. **Model lifecycle.** The model name is Config Data (`llm_model`). A retired or unknown
   model (410/404) stops the unit with the provider's own message and the alert names
   `llm_fallback_model`; switching is a Config Data change, never automatic. A deprecation
   warning in a successful answer produces one warning record.
6. **Order** through workflow 9, then one stable result echoing unit and claim IDs.

**Offline evaluation set.** `fixtures/eval/` holds documents with recorded model answers and
expected outcomes (faithful copy, improved value, prose wrapper, unknown unit, unit the
destination rejects, invented line, ambiguous date, normalization of case/punctuation/unit
words, profile fallbacks and derived date, missing currency, truncated value, missing PO).
`tests/ai-pipeline-eval.test.js` replays every case through the embedded scripts against the
mock's reference lists, so a prompt, mapping-table or profile change is tested like code.

**Why this way.** The model is good at finding text and bad at being trusted with it. Making
it copy, and making code do every conversion and every decision, turns "the model was
creative" into a validation error with the original text in it. Enrichment is business
policy, so it lives in rules that can be read and tested, after the model and re-checked.

**Not handled.** Word-boundary grounding cannot tell a truncated value ("Northwind" from
"Northwind Fasteners") from a correct one; the profile's supplier check catches it for
known senders only (eval case 11). Profiles and mapping tables are constants in the scripts;
a production version would load them from a table. One document format.

### 8. One error-record builder (workflow 5)

**What it does.** Every failure, from any workflow, is sent as the same error contract and
built into the same record by one script. The record's message is one sentence naming the
service, the status, the provider's message and the business reference, for example:

> Acme mock provider returned HTTP 410 during llm.extract for email-msg-1001: Model
> acme-extract-v0 was retired on 2026-10-01 and no longer accepts requests; use
> acme-extract-v2.

> Acme order API returned HTTP 503 during orders.create for acme-order-email-msg-1004:
> orders.create ended with server error (Order service is temporarily unavailable);
> reconciliation confirmed no order was created, so a retry is safe.

> Acme order API failed with timeout during orders.create for acme-order-email-msg-1005:
> orders.create ended with timeout (ETIMEDOUT: request timed out) and the reconciliation
> lookup also failed; the order may or may not exist. Do not replay before checking the
> destination.

(Taken from the offline simulation; the timeout text inside the parentheses is whatever the
HTTP step reports, which in Tray is not verified.)

The record is appended to a Project-storage log. That append uses manual error handling:
if it fails, the record goes to an Account-scoped fallback log and the caller is told which
sink holds it. No email or other outbound notification is sent.

**Error contract:** `source_workflow, stage, error_type, service, operation, status_code,
provider_message, summary, business_reference, correlation_id, severity (error|warning),
do_not_replay, details` (plus `caller_execution_log_url`).

**Why this way.** One builder means one wording and one shape to search. Quoting the
provider's message, not paraphrasing it, is what makes a retirement notice or a validation
message actionable. Ownership rules (the hop records HTTP failures, the order workflow
records reconciliation outcomes, the worker records only its own findings) keep it to one
record per failure.

**Not handled.** No delivery to people, no deduplication across runs, no retention: the log
grows until someone trims it. If both sinks fail, the run fails and Tray's own run history
is the last resort.

### 9. Environment guard with config-only differences (workflows 1, 6)

**What it does.** `acme_environment` (`demo`, `test`, `prod`) is the only thing that says
which environment a project is. The shared hop refuses to send anything when it is blank or
unknown, sends it as `x-acme-environment` on every request, and refuses a 2xx answer whose
`environment` differs. The provider checks the header **before** any action and answers 409
`environment_mismatch`, so a demo project pointed at a production provider cannot write.

Environments differ only in Config Data values (environment name, provider URL, tokens,
secrets, model names, limits); the exports are identical. Titles such as `[DEMO]` are
labels, not controls.

**Not handled.** In this single-project demo both sides read the same key, so the guard only
trips if `mock_provider_webhook_url` is pointed at another project's mock (the tests
simulate that). It protects against a misconfigured URL, not against a malicious caller.

## Config Data

Every key below is in each export's `settings.config` with the default shown. Secrets and
the provider URL are blank and must be filled in Tray after import.

| Key | Default in export | Secret | Read by | Purpose |
| --- | --- | --- | --- | --- |
| `acme_environment` | `demo` | no | Mock Provider API; Shared - HTTP Request With Retry | Environment this project belongs to (demo, test or prod). The shared HTTP hop sends it; the mock provider refuses requests from another environment. |
| `mock_provider_webhook_url` | (blank) | no | Shared - HTTP Request With Retry | Webhook URL of the Mock Provider API workflow (copy it from that trigger). The only outbound URL in the project. |
| `mock_provider_csrf_token` | (blank) | yes | Mock Provider API (trigger); Shared - HTTP Request With Retry | Protects the mock provider webhook; sent as x-csrf-token. |
| `intake_csrf_token` | (blank) | yes | Intake - Webhook Listener (trigger) | Protects the intake webhook at the Tray platform level (x-csrf-token). |
| `intake_shared_secret` | (blank) | yes | Intake - Webhook Listener | Application-level secret the sender puts in x-acme-intake-secret; checked inside the workflow (401 on mismatch, 503 when blank). |
| `replay_csrf_token` | (blank) | yes | Queue - Replay Unit (trigger) | Protects the operator replay webhook (x-csrf-token). |
| `mock_client_id` | `acme-supply-demo` | no | Auth - Token Lifecycle | Client identifier sent to the mock login (not a credential). |
| `token_refresh_margin_seconds` | `300` | no | Auth - Token Lifecycle | Safety margin subtracted from the token expiry; the hop stops using the token this early. |
| `http_max_attempts` | `3` | no | Shared - HTTP Request With Retry | Attempts per request in the shared HTTP hop (first try included), 1-5. |
| `http_retry_delay_seconds` | `2` | no | Shared - HTTP Request With Retry | Fixed wait between retries in the shared HTTP hop, 1-30 seconds. |
| `mock_delay_seconds` | `30` | no | Mock Provider API | How long the mock waits for the "delay" fault; above the hop's 20 s timeout so the caller sees a timeout. |
| `llm_model` | `acme-extract-v2` | no | Extraction - LLM With Validation And Replay | Model used for extraction. Changing model is a config change only. |
| `llm_fallback_model` | `acme-extract-v2` | no | Extraction - LLM With Validation And Replay | Model named in the alert when llm_model is retired; an operator copies it into llm_model. |
| `queue_lease_minutes` | `30` | no | Queue - Supervisor | How long a supervisor run holds the queue lease (1-240). |
| `queue_claim_stale_minutes` | `60` | no | Queue - Replay Unit | Age after which an in_progress claim counts as crashed and may be replayed. |

Storage keys used (Project scope unless noted): `acme_mock_access_token`,
`acme_mock_provider_state`, `acme_queue_index`, `acme_queue_unit_<unit_id>`,
`acme_queue_supervisor_lease`, `acme_ops_error_log`, and `acme_ops_error_log_fallback`
(Account scope).

## Identifiers that only exist after the canvases are created

The exports contain clearly named placeholders where Tray needs a live ID:

| Placeholder | Where (JSON path under `workflows[0]`) | Needed for |
| --- | --- | --- |
| `PLACEHOLDER_WORKFLOW_ID__<NAME>` | `steps.call-workflow-N.properties.workflow_id.value` and `dependencies[i].id` | **Runtime**: which workflow a call-workflow step calls |
| same | inside `description` links of call-workflow, storage-get and HTTP steps | Traceability only (link to the writer or destination canvas) |
| `PLACEHOLDER_WORKSPACE_ID`, `PLACEHOLDER_PROJECT_ID` | `workspace_id`, `project_id`, and inside every description link | Export envelope and links |
| `PLACEHOLDER_CREATOR_ID` | `creator` | Export envelope |

`workflows[0].id` and `group` are deterministic UUIDs generated locally; they do not match
anything in a real workspace (importing into an existing canvas keeps the canvas identity).

Call targets per export:

| Export | Steps and target |
| --- | --- |
| `02-auth-token-lifecycle.json` | `call-workflow-1` -> SHARED_HTTP, `call-workflow-2` -> OPS_ERROR_HANDLER |
| `03-intake-webhook-listener.json` | `call-workflow-1` -> OPS_ERROR_HANDLER |
| `04-extraction-llm-validation-replay.json` | `call-workflow-1..3` -> SHARED_HTTP, `call-workflow-4` -> ORDERS, `call-workflow-5` -> OPS_ERROR_HANDLER |
| `06-shared-http-request-with-retry.json` | `call-workflow-1` -> OPS_ERROR_HANDLER |
| `07-queue-supervisor.json` | `call-workflow-1` -> EXTRACTION |
| `09-orders-create-with-reconciliation.json` | `call-workflow-1..3` -> SHARED_HTTP, `call-workflow-4` -> OPS_ERROR_HANDLER |

## Import and run in your own Tray workspace

1. Create a project and nine empty workflows with the exact titles in the table above.
2. Copy `live-ids.example.json` to `live-ids.json` (git-ignored), fill in the workspace,
   project, creator and nine workflow IDs, and build filled copies:
   `node generator/build.js --live-ids live-ids.json --out dist` (refuses to write if any
   placeholder is left).
3. Create the Config Data keys in the project **before** importing, so the protected
   webhooks initialize: generate random values for the four `*_csrf_token`/secret keys,
   keep the defaults for the rest.
4. Import each `dist/*.json` into its canvas, in this order so callees exist first:
   05 Ops, 01 Mock, 06 Shared HTTP, 02 Auth, 09 Orders, 04 Extraction, 07 Supervisor,
   08 Replay, 03 Intake. Open each canvas and check the editor shows no warnings.
5. Copy the Mock Provider trigger URL into `mock_provider_webhook_url`.
6. Enable the Mock Provider, Intake and Replay webhooks and the Auth schedule; run the Auth
   workflow once by hand so a token exists.
7. Send fixtures (from a machine where you set the variables, not from the repo):
   `INTAKE_WEBHOOK_URL=... INTAKE_CSRF_TOKEN=... INTAKE_SHARED_SECRET=... node tools/send-fixture.js fixtures/webhook/valid-email-received.json`
8. Run the Queue Supervisor by hand and read the unit, order and error-log values in
   Project storage. Try `fixtures/webhook/fault-*.json`, `llm_model = acme-extract-v0`
   (retired) or `-v1` (deprecated).

## Development

Requirements: Node.js 20 or later; no npm dependencies.

```bash
node generator/build.js            # regenerate exports/ from generator/ and scripts/
node generator/build.js --check    # fail if exports/ is stale (also covered by the tests)
node --test                        # all suites
```

The generator is the source of behavior: edit a script or a workflow definition, rebuild,
review the JSON diff. The tests prove that every script body embedded in an export is
byte-identical to a file in `scripts/`, that every file is used, that two builds are
identical, that no script step directly follows another script step, that call targets and
dependencies agree, and that this README's Config Data table lists exactly the generator's
keys.

`tests/sim.js` is an offline simulation of the wiring: it calls the real script files in
the order the exports wire them, with in-memory storage and the mock script standing in for
HTTP. It shows the pieces compose (retry counts, single records, reconciliation, queue
states); it is not evidence of how Tray executes the exports.

## What is and is not verified

Run on Windows 11, Node.js 24.14.1, Python 3.14.3, on 2026-12-09:

| Check | Result |
| --- | --- |
| `node --test` | **76 tests, 76 passed** (unit tests per script, 12-case evaluation set, 14 wiring-simulation scenario tests, export/script sync checks) |
| `node generator/build.js --check` | Pass: 9 exports match the generator; two builds are byte-identical |
| Structural validator, strict documentation mode, on each of the 9 exports | Pass (steps vs. structure, JSON paths, connector names, manual-error branches, loop breaks, version ID, step documentation) |
| Secret scanner over the whole directory | Pass, no findings |

### Deployed and executed in a live Tray workspace

All 9 workflows were imported into a Tray trial workspace on 2026-12-09, with the
Config Data keys above, and exercised end to end through the real webhook URLs:

| Scenario | How it was driven | Observed in the Tray execution logs |
| --- | --- | --- |
| Wrong shared secret | `send-fixture.js wrong-secret.json` | HTTP 401, stable error body |
| Missing shared secret | `send-fixture.js missing-secret.json` | HTTP 401 |
| Invalid payload | `send-fixture.js invalid-payload.json` | HTTP 400 with per-field errors |
| Valid order email | `send-fixture.js valid-email-received.json`, then the supervisor | HTTP 202, unit staged; worker result `order_created` |
| Model needs self-repair | `valid-needs-self-repair.json` | First answer rejected for text outside the JSON object **and** a supplier name the model "improved" beyond the source text; one replay with those errors; `order_created` |
| Per-customer enrichment | `valid-globex-enrichment.json` | `order_created` after the profile stage |
| Create reply lost | `fault-lost-response.json` | Create reported as uncertain; read-only lookup found the order; `confirmed_created` |
| Outcome unknown | `fault-still-unknown.json` | `still_unknown`, `do_not_replay: true`; the supervisor stopped the batch after this unsafe outcome, as designed |
| Rate limited once | `fault-rate-limited-once.json` | Lookup first (not found), then create succeeded on attempt 2 after a 429 |
| Expired token | Supervisor run two hours after the token was stored, with the refresh schedule disabled | Unit finalized as `failed_retryable` without calling the provider; reset through the protected replay webhook (`failed_retryable → staged`), token refreshed, next run created the order |
| Token lifecycle | Manual test run of the scheduled workflow | Login through the shared HTTP hop, expiry computed, token record stored |

![Self-repair branch of the extraction workflow in the Tray builder](docs/extraction-self-repair-canvas.jpg)

Two changes were needed on import and are already in this repository: Tray rejects step
descriptions above a length limit (three storage steps listed every writer link and were
shortened), and one comment in the mock provider tripped the deployment tool's secret
guard and was reworded.

**Not verified:**

- The `delay` (timeout) and `malformed` faults of the mock provider were not driven
  against the live workspace; their handling is covered only by the offline tests.
- The scheduled refresh was run manually, not left enabled on its 45-minute schedule.
- The queue keeps its state in Project storage, which has no compare-and-set: two
  supervisors racing on the same unit were not tested and are possible in principle.
- Connector versions are the ones accepted by the trial workspace on import; newer
  versions may exist in the builder.
- The model is a scripted mock. Nothing here measures a real LLM's extraction quality.
