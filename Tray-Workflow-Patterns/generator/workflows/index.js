"use strict";
/*
 * The nine workflows of the Acme Supply demo project. Each definition is
 * { slug, file, title, description, dependencies, steps, structure }.
 */

const { L, LINKS, KEYS, unitKey, callHop, reportToOps } = require("./common");
const { jp, str, int, bool, obj, arr, nul } = L;

// ----------------------------
// 1. Mock Provider API
// ----------------------------

const mockProvider = {
  "slug": "mock-provider",
  "file": "01-mock-provider-api.json",
  "title": "[DEMO] Mock Provider API",
  "description": "Simulated identity, LLM, reference-data and order APIs for the Acme Supply demo, with failures on demand (429, 5xx, delay, malformed body, lost response). Stateful: created orders live in Project storage.",
  "steps": {
    "trigger": L.webhookTrigger("Receive Mock API Request", "mock_provider_csrf_token"),
    "storage-1": L.storage("get", "Read Mock Provider State",
      "Created orders and fault counters, written by this workflow: " + LINKS.MOCK_PROVIDER, "Project", KEYS.MOCK_STATE, { "default_value": obj({}) }),
    "script-1": L.script("Route Mock Action",
      "Environment guard, action routing, fault injection and state change.",
      "mock-provider/script-1__route-mock-action.js", [
        ["body", jp("$.steps.trigger.body", obj({}))],
        ["headers", jp("$.steps.trigger.headers", obj({}))],
        ["state", jp("$.steps.storage-1.value", obj({}))],
        ["environment", jp("$.config.acme_environment", str(""))],
        ["delay_seconds", jp("$.config.mock_delay_seconds", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("State Changed?", [[jp("$.steps.script-1.result.state_changed"), true]]),
    "storage-2": L.storage("set", "Write Mock Provider State", "Persists created orders and fault counters.", "Project", KEYS.MOCK_STATE, {
      "value": jp("$.steps.script-1.result.state"),
    }),
    "boolean-condition-2": L.booleanCondition("Delay Requested?", [[jp("$.steps.script-1.result.should_delay"), true]]),
    "delay-1": L.delay("Simulate Slow Provider", "Fault \"delay\": waits longer than the caller's HTTP timeout.", jp("$.steps.script-1.result.delay_seconds")),
    "trigger-reply-1": L.triggerReply("Reply With Mock Response", jp("$.steps.script-1.result.status_code"), jp("$.steps.script-1.result.body")),
  },
  "structure": [
    L.N("trigger"),
    L.N("storage-1"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [L.N("storage-2")], []),
    L.IF("boolean-condition-2", [L.N("delay-1")], []),
    L.N("trigger-reply-1"),
  ],
};

// ----------------------------
// 2. Auth - Token Lifecycle
// ----------------------------

const authTokenLifecycle = {
  "slug": "auth-token-lifecycle",
  "file": "02-auth-token-lifecycle.json",
  "title": "[DEMO] Auth - Token Lifecycle",
  "description": "Every 45 minutes: logs in through the shared HTTP hop, computes an absolute expiry minus a safety margin, and stores the token record in Project storage. Readers never log in themselves.",
  "dependencies": ["SHARED_HTTP", "OPS_ERROR_HANDLER"],
  "steps": {
    "trigger": L.scheduledSimple("Every 45 Minutes", 45, "minutes"),
    "call-workflow-1": callHop("Log In Through Shared HTTP Hop", "auth.login",
      obj({ "action": str("auth.login"), "client_id": jp("$.config.mock_client_id") }),
      { "idempotent": true, "requires_token": false, "business_reference": str("mock-provider-token"), "correlation_id": jp("$.env.execution_log_url") }),
    "script-1": L.script("Compute Token Expiry",
      "Token record with expires_at and usable_until (expiry minus margin).",
      "auth-token-lifecycle/script-1__compute-token-expiry.js", [
        ["login_contract", jp("$.steps.call-workflow-1.response", obj({}))],
        ["margin_seconds", jp("$.config.token_refresh_margin_seconds", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("Token Record Valid?", [[jp("$.steps.script-1.result.should_continue"), true]]),
    "storage-1": L.storage("set", "Store Access Token Record", "Writes the token record read by the shared HTTP hop.", "Project", KEYS.TOKEN_RECORD, {
      "value": jp("$.steps.script-1.result.token_record"),
    }),
    "boolean-condition-2": L.booleanCondition("Failure Not Yet Recorded?", [[jp("$.steps.script-1.result.needs_alert"), true]]),
    "call-workflow-2": reportToOps("Record Token Refresh Failure", jp("$.steps.script-1.result.alert_entry")),
  },
  "structure": [
    L.N("trigger"),
    L.N("call-workflow-1"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [L.N("storage-1")], [
      L.IF("boolean-condition-2", [L.N("call-workflow-2")], []),
    ]),
  ],
};

// ----------------------------
// 3. Intake - Webhook Listener
// ----------------------------

const intake = {
  "slug": "intake-webhook-listener",
  "file": "03-intake-webhook-listener.json",
  "title": "[DEMO] Intake - Webhook Listener",
  "description": "Receives Acme Supply email events, checks the shared-secret header, validates the payload, durably stages email.received as a queue unit (upsert that never overwrites work in progress), records email.bounced, and replies 202/400/401/503 with a stable body.",
  "dependencies": ["OPS_ERROR_HANDLER"],
  "steps": {
    "trigger": L.webhookTrigger("Receive Email Event", "intake_csrf_token"),
    "script-1": L.script("Verify Secret And Validate Event",
      "Constant-time shared-secret check, payload validation, reply and route decision.",
      "intake-webhook-listener/script-1__verify-and-validate-event.js", [
        ["headers", jp("$.steps.trigger.headers", obj({}))],
        ["body", jp("$.steps.trigger.body", obj({}))],
        ["expected_secret", jp("$.config.intake_shared_secret", str(""))],
      ]),
    "branch-1": L.branchStep("Route By Event Type", jp("$.steps.script-1.result.route"), [
      ["email.received", "Email received"],
      ["email.bounced", "Email bounced"],
    ]),
    "storage-1": L.storage("get", "Read Queue Unit",
      "Reads the unit. Writers: this workflow, Queue - Replay Unit and Queue - Supervisor " + LINKS.SUPERVISOR,
      "Project", unitKey("$.steps.script-1.result.unit_id"), { "default_value": obj({}) }),
    "script-2": L.script("Stage Unit (Upsert)",
      "Creates or refreshes a staged unit; never touches in-progress or finalized units.",
      "intake-webhook-listener/script-2__stage-unit.js", [
        ["existing_unit", jp("$.steps.storage-1.value", obj({}))],
        ["unit_id", jp("$.steps.script-1.result.unit_id")],
        ["email", jp("$.steps.script-1.result.email")],
        ["correlation_id", jp("$.steps.script-1.result.correlation_id")],
        ["reply_body", jp("$.steps.script-1.result.reply_body")],
      ]),
    "boolean-condition-1": L.booleanCondition("Unit Changed?", [[jp("$.steps.script-2.result.should_write"), true]]),
    "storage-2": L.storage("set", "Write Queue Unit", "Stores the staged unit.", "Project", unitKey("$.steps.script-1.result.unit_id"), {
      "value": jp("$.steps.script-2.result.unit"),
    }),
    "boolean-condition-2": L.booleanCondition("New Unit?", [[jp("$.steps.script-2.result.is_new"), true]]),
    "storage-3": L.storage("append_to_list", "Append Unit To Queue Index", "Adds the new unit ID to the queue index read by the supervisor.", "Project", KEYS.QUEUE_INDEX, {
      "value": jp("$.steps.script-1.result.unit_id"),
      "create_if_missing": bool(true),
    }),
    "call-workflow-1": reportToOps("Record Bounce", jp("$.steps.script-1.result.bounce_alert")),
    "trigger-reply-1": L.triggerReply("Reply To Sender",
      jp("$.steps.script-2.result.http_status", jp("$.steps.script-1.result.http_status")),
      jp("$.steps.script-2.result.reply_body", jp("$.steps.script-1.result.reply_body"))),
  },
  "structure": [
    L.N("trigger"),
    L.N("script-1"),
    L.BRANCH("branch-1", {
      "branch1": [
        L.N("storage-1"),
        L.N("script-2"),
        L.IF("boolean-condition-1", [
          L.N("storage-2"),
          L.IF("boolean-condition-2", [L.N("storage-3")], []),
        ], []),
      ],
      "branch2": [L.N("call-workflow-1")],
      "__default__": [],
    }),
    L.N("trigger-reply-1"),
  ],
};

// ----------------------------
// 4. Extraction - AI pipeline worker
// ----------------------------

const extraction = {
  "slug": "extraction",
  "file": "04-extraction-llm-validation-replay.json",
  "title": "[DEMO] Extraction - LLM With Validation And Replay",
  "description": "Callable queue worker. Copy-only LLM extraction, deterministic grounding/mapping validation against the destination's lists, one bounded self-repair, rule-driven profile enrichment re-checked by code, model lifecycle handling, then order creation with reconciliation. Returns one stable result.",
  "dependencies": ["SHARED_HTTP", "ORDERS", "OPS_ERROR_HANDLER"],
  "steps": {
    "trigger": L.callableTrigger("Receive Queue Unit"),
    "script-1": L.script("Prepare Extraction",
      "Worker input and model config checks; copy-only prompt; attempt 1 and reference requests.",
      "extraction-llm-replay/script-1__prepare-extraction.js", [
        ["worker_input", jp("$.steps.trigger.data", obj({}))],
        ["model", jp("$.config.llm_model", str(""))],
        ["fallback_model", jp("$.config.llm_fallback_model", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("Ready To Extract?", [[jp("$.steps.script-1.result.should_continue"), true]]),
    "call-workflow-1": callHop("Fetch Destination Reference Lists", "reference.list",
      jp("$.steps.script-1.result.reference_request"),
      { "idempotent": true, "requires_token": true, "business_reference": jp("$.steps.script-1.result.unit_id"), "correlation_id": jp("$.steps.script-1.result.correlation_id") }),
    "call-workflow-2": callHop("Ask Model (Attempt 1)", "llm.extract",
      jp("$.steps.script-1.result.llm_request"),
      { "idempotent": true, "requires_token": true, "business_reference": jp("$.steps.script-1.result.unit_id"), "correlation_id": jp("$.steps.script-1.result.correlation_id") }),
    "script-2": L.script("Validate And Ground (Attempt 1)",
      "Lifecycle, grounding, code conversion and enum mapping; plans one repair.",
      "extraction-llm-replay/script-2__validate-and-ground.js", [
        ["llm_contract", jp("$.steps.call-workflow-2.response", obj({}))],
        ["reference_contract", jp("$.steps.call-workflow-1.response", obj({}))],
        ["document_text", jp("$.steps.script-1.result.document_text")],
        ["sent_request", jp("$.steps.script-1.result.llm_request")],
        ["base_prompt", jp("$.steps.script-1.result.base_prompt")],
        ["fallback_model", jp("$.steps.script-1.result.fallback_model")],
      ]),
    "boolean-condition-2": L.booleanCondition("Needs Self-Repair?", [[jp("$.steps.script-2.result.needs_repair"), true]]),
    "call-workflow-3": callHop("Ask Model (Repair Attempt)", "llm.extract",
      jp("$.steps.script-2.result.repair_request"),
      { "idempotent": true, "requires_token": true, "business_reference": jp("$.steps.script-1.result.unit_id"), "correlation_id": jp("$.steps.script-1.result.correlation_id") }),
    "script-3": L.script("Validate And Ground (Repair Attempt)",
      "Same validator as attempt 1; never plans another repair.",
      "extraction-llm-replay/script-2__validate-and-ground.js", [
        ["llm_contract", jp("$.steps.call-workflow-3.response", obj({}))],
        ["reference_contract", jp("$.steps.call-workflow-1.response", obj({}))],
        ["document_text", jp("$.steps.script-1.result.document_text")],
        ["sent_request", jp("$.steps.script-2.result.repair_request")],
        ["base_prompt", jp("$.steps.script-1.result.base_prompt")],
        ["fallback_model", jp("$.steps.script-1.result.fallback_model")],
      ]),
    "boolean-condition-3": L.booleanCondition("Extraction Valid?", [[jp("$.steps.script-3.result.valid", jp("$.steps.script-2.result.valid")), true]]),
    "script-4": L.script("Enrich With Customer Profile And Re-Check",
      "Fallbacks, derived values and overrides in a fixed order, then a full code re-check.",
      "extraction-llm-replay/script-4__enrich-and-recheck.js", [
        ["extraction", jp("$.steps.script-3.result.extraction", jp("$.steps.script-2.result.extraction"))],
        ["sender_domain", jp("$.steps.script-1.result.sender_domain")],
        ["received_at", jp("$.steps.script-1.result.received_at")],
        ["reference_contract", jp("$.steps.call-workflow-1.response", obj({}))],
        ["unit_id", jp("$.steps.script-1.result.unit_id")],
      ]),
    "boolean-condition-4": L.booleanCondition("Order Passed Re-Check?", [[jp("$.steps.script-4.result.valid"), true]]),
    "call-workflow-4": L.callWorkflow("Create Order With Reconciliation",
      "Find-before-create, create, and reconcile an uncertain write: " + LINKS.ORDERS,
      "ORDERS",
      obj({
        "order": jp("$.steps.script-4.result.order"),
        "external_reference": jp("$.steps.script-4.result.external_reference"),
        "controls": jp("$.steps.script-1.result.controls"),
        "correlation_id": jp("$.steps.script-1.result.correlation_id"),
      })),
    "script-5": L.script("Build Worker Result",
      "One stable result for the supervisor; decides the worker's own record.",
      "extraction-llm-replay/script-5__build-worker-result.js", [
        ["preparation", jp("$.steps.script-1.result", obj({}))],
        ["first_validation", jp("$.steps.script-2.result", obj({}))],
        ["repair_validation", jp("$.steps.script-3.result", obj({}))],
        ["enrichment", jp("$.steps.script-4.result", obj({}))],
        ["order_outcome", jp("$.steps.call-workflow-4.response", obj({}))],
      ]),
    "boolean-condition-5": L.booleanCondition("Worker Finding To Record?", [[jp("$.steps.script-5.result.needs_alert"), true]]),
    "call-workflow-5": reportToOps("Record Worker Finding", jp("$.steps.script-5.result.alert_entry")),
    "callable-workflow-response-1": L.callableResponse("Return Worker Result", jp("$.steps.script-5.result.result")),
  },
  "structure": [
    L.N("trigger"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [
      L.N("call-workflow-1"),
      L.N("call-workflow-2"),
      L.N("script-2"),
      L.IF("boolean-condition-2", [L.N("call-workflow-3"), L.N("script-3")], []),
      L.IF("boolean-condition-3", [
        L.N("script-4"),
        L.IF("boolean-condition-4", [L.N("call-workflow-4")], []),
      ], []),
    ], []),
    L.N("script-5"),
    L.IF("boolean-condition-5", [L.N("call-workflow-5")], []),
    L.N("callable-workflow-response-1"),
  ],
};

// ----------------------------
// 5. Ops - Error Handler And Alert
// ----------------------------

const ops = {
  "slug": "ops-error-handler",
  "file": "05-ops-error-handler-alert.json",
  "title": "[DEMO] Ops - Error Handler And Alert",
  "description": "Callable. The single error-record builder: one record shape and one readable sentence per failure, appended to a Project-storage log, with an Account-scoped fallback log when the primary write fails. Sends no outbound notification.",
  "steps": {
    "trigger": L.callableTrigger("Receive Error Contract"),
    "script-1": L.script("Build Error Record",
      "One record builder; the message names service, status, provider message and business reference.",
      "ops-error-handler/script-1__build-error-record.js", [
        ["error", jp("$.steps.trigger.data.error", obj({}))],
        ["caller_execution_log_url", jp("$.steps.trigger.data.caller_execution_log_url", str(""))],
        ["reporter_execution_log_url", jp("$.env.execution_log_url")],
      ]),
    "storage-1": L.storage("append_to_list", "Append To Error Log", "Primary sink: Project-scoped error log.", "Project", KEYS.ERROR_LOG, {
      "value": jp("$.steps.script-1.result.record"),
      "create_if_missing": bool(true),
    }, { "strategy": "manual" }),
    "storage-2": L.storage("append_to_list", "Append To Fallback Error Log", "Fallback sink when the primary append fails: Account-scoped log.", "Account", KEYS.ERROR_LOG_FALLBACK, {
      "value": jp("$.steps.script-1.result.record"),
      "create_if_missing": bool(true),
    }),
    "script-2": L.script("Build Reporter Response",
      "Tells the caller which sink holds the record.",
      "ops-error-handler/script-2__build-reporter-response.js", [
        ["record", jp("$.steps.script-1.result.record")],
        ["primary_error", jp("$.errors.storage-1", nul())],
      ]),
    "callable-workflow-response-1": L.callableResponse("Return Record Receipt", jp("$.steps.script-2.result.response")),
  },
  "structure": [
    L.N("trigger"),
    L.N("script-1"),
    L.MANUAL("storage-1", [], [L.N("storage-2")]),
    L.N("script-2"),
    L.N("callable-workflow-response-1"),
  ],
};

// ----------------------------
// 6. Shared - HTTP Request With Retry
// ----------------------------

function classifyVariables(response_path, transport_path) {
  return [
    ["response", response_path],
    ["transport_error", transport_path],
    ["loop_index", jp("$.steps.loop-1.index")],
    ["max_attempts", jp("$.steps.script-1.result.max_attempts")],
    ["idempotent", jp("$.steps.script-1.result.idempotent")],
    ["expected_environment", jp("$.steps.script-1.result.environment")],
  ];
}

const sharedHttp = {
  "slug": "shared-http",
  "file": "06-shared-http-request-with-retry.json",
  "title": "[DEMO] Shared - HTTP Request With Retry",
  "description": "Callable. The only workflow that makes HTTP calls. Guards environment and token, sends the request, retries a fixed number of times only on timeout, refused connection, 5xx and 429 (timeouts and 5xx only for idempotent requests), answers with one contract, and records a definitive failure exactly once.",
  "dependencies": ["OPS_ERROR_HANDLER"],
  "steps": {
    "trigger": L.callableTrigger("Receive Request"),
    "storage-1": L.storage("get", "Read Stored Access Token",
      "Token record for the Authorization header. Auth Handler: " + LINKS.AUTH, "Project", KEYS.TOKEN_RECORD, { "default_value": obj({ "access_token": str("") }) }),
    "script-1": L.script("Prepare Request And Guards",
      "Environment guard, token guard, request validation and retry policy.",
      "shared-http-retry/script-1__prepare-request.js", [
        ["request", jp("$.steps.trigger.data", obj({}))],
        ["token_record", jp("$.steps.storage-1.value", obj({}))],
        ["environment", jp("$.config.acme_environment", str(""))],
        ["max_attempts", jp("$.config.http_max_attempts", str(""))],
        ["retry_delay_seconds", jp("$.config.http_retry_delay_seconds", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("Send Request?", [[jp("$.steps.script-1.result.should_send"), true]]),
    "loop-1": L.loopForever("Bounded Retry Loop"),
    "http-client-1": L.httpPost("Send Request To Mock Provider",
      "POST to the mock provider webhook (all Acme provider operations). Destination workflow: " + LINKS.MOCK_PROVIDER, {
        "url": jp("$.config.mock_provider_webhook_url"),
        "headers": [
          ["content-type", "application/json"],
          ["x-csrf-token", "{$.config.mock_provider_csrf_token}"],
          ["workflow_title", "{$.env.workflow_title}"],
          ["execution_log_url", "{$.env.execution_log_url}"],
          ["correlation_id", "{$.steps.script-1.result.correlation_id}"],
          ["x-acme-environment", "{$.steps.script-1.result.environment}"],
          ["authorization", "Bearer {$.steps.storage-1.value.access_token}"],
        ],
        "body": jp("$.steps.script-1.result.request_body"),
        "timeout_ms": 20000,
        "error_handling": { "strategy": "manual" },
      }),
    "script-2": L.script("Classify Received Response",
      "Classifies the received status/body and decides retry or stop.",
      "shared-http-retry/script-2__classify-attempt.js",
      classifyVariables(jp("$.steps.http-client-1.response", obj({})), obj({}))),
    "boolean-condition-2": L.booleanCondition("Stop After Response?", [[jp("$.steps.script-2.result.should_break"), true]]),
    "break-loop-1": L.breakLoop("Exit Retry Loop"),
    "delay-1": L.delay("Wait Before Retry", "Fixed retry delay from Config Data.", jp("$.steps.script-1.result.retry_delay_seconds")),
    "script-3": L.script("Classify Transport Failure",
      "Same classifier for timeouts, refused connections and other transport errors.",
      "shared-http-retry/script-2__classify-attempt.js",
      classifyVariables(obj({}), jp("$.errors.http-client-1", obj({})))),
    "boolean-condition-3": L.booleanCondition("Stop After Transport Failure?", [[jp("$.steps.script-3.result.should_break"), true]]),
    "break-loop-2": L.breakLoop("Exit Retry Loop After Transport Failure"),
    "delay-2": L.delay("Wait Before Retry After Transport Failure", "Fixed retry delay from Config Data.", jp("$.steps.script-1.result.retry_delay_seconds")),
    "script-4": L.script("Build Response Contract",
      "One contract for every caller; decides whether this hop records the failure.",
      "shared-http-retry/script-4__build-response-contract.js", [
        ["preparation", jp("$.steps.script-1.result")],
        ["received", jp("$.steps.script-2.result", obj({}))],
        ["transport", jp("$.steps.script-3.result", obj({}))],
      ]),
    "boolean-condition-4": L.booleanCondition("Record Failure Here?", [[jp("$.steps.script-4.result.needs_report"), true]]),
    "call-workflow-1": reportToOps("Record HTTP Failure Once", jp("$.steps.script-4.result.error_record_input")),
    "callable-workflow-response-1": L.callableResponse("Return Response Contract", jp("$.steps.script-4.result.contract")),
  },
  "structure": [
    L.N("trigger"),
    L.N("storage-1"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [
      L.LOOP("loop-1", [
        L.MANUAL("http-client-1", [
          L.N("script-2"),
          L.IF("boolean-condition-2", [L.BREAK("break-loop-1", "loop-1")], [L.N("delay-1")]),
        ], [
          L.N("script-3"),
          L.IF("boolean-condition-3", [L.BREAK("break-loop-2", "loop-1")], [L.N("delay-2")]),
        ]),
      ]),
    ], []),
    L.N("script-4"),
    L.IF("boolean-condition-4", [L.N("call-workflow-1")], []),
    L.N("callable-workflow-response-1"),
  ],
};

// ----------------------------
// 7. Queue - Supervisor
// ----------------------------

const supervisor = {
  "slug": "queue-supervisor",
  "file": "07-queue-supervisor.json",
  "title": "[DEMO] Queue - Supervisor",
  "description": "Manual run. Takes the queue lease and an immutable snapshot of the index, then one unit at a time: claim, call the extraction worker, re-read, finalize idempotently, and stop the batch after an unsafe outcome.",
  "dependencies": ["EXTRACTION"],
  "steps": {
    "trigger": L.manualTrigger("Run Queue Supervisor"),
    "storage-1": L.storage("get", "Read Queue Index",
      "Unit IDs appended by Intake: " + LINKS.INTAKE, "Project", KEYS.QUEUE_INDEX, { "default_value": arr([]) }),
    "storage-2": L.storage("get", "Read Supervisor Lease",
      "Lease written by this workflow: " + LINKS.SUPERVISOR, "Project", KEYS.QUEUE_LEASE, { "default_value": obj({}) }),
    "script-1": L.script("Take Lease And Snapshot",
      "One supervisor at a time; freezes the unit list for this run.",
      "queue-supervisor/script-1__take-snapshot.js", [
        ["index", jp("$.steps.storage-1.value", arr([]))],
        ["lease", jp("$.steps.storage-2.value", obj({}))],
        ["lease_minutes", jp("$.config.queue_lease_minutes", str(""))],
        ["run_id", jp("$.env.execution_log_url")],
      ]),
    "boolean-condition-1": L.booleanCondition("Lease Acquired?", [[jp("$.steps.script-1.result.should_run"), true]]),
    "storage-3": L.storage("set", "Write Supervisor Lease", "Stores this run's lease.", "Project", KEYS.QUEUE_LEASE, {
      "value": jp("$.steps.script-1.result.lease"),
    }),
    "loop-1": L.loopArray("For Each Unit In Snapshot", jp("$.steps.script-1.result.snapshot")),
    "storage-4": L.storage("get", "Read Unit Before Claim",
      "Writers: this workflow, Queue - Replay Unit and Intake " + LINKS.INTAKE,
      "Project", unitKey("$.steps.loop-1.value.unit_id"), { "default_value": obj({}) }),
    "script-2": L.script("Claim Unit",
      "Only a staged unit is claimed: status in_progress, claim_id, claimed_at.",
      "queue-supervisor/script-2__claim-unit.js", [
        ["unit", jp("$.steps.storage-4.value", obj({}))],
        ["expected_unit_id", jp("$.steps.loop-1.value.unit_id")],
        ["run_id", jp("$.env.execution_log_url")],
      ]),
    "boolean-condition-2": L.booleanCondition("Unit Claimed?", [[jp("$.steps.script-2.result.should_process"), true]]),
    "storage-5": L.storage("set", "Write Claim", "Stores the claimed unit before the worker runs.", "Project", unitKey("$.steps.loop-1.value.unit_id"), {
      "value": jp("$.steps.script-2.result.claimed_unit"),
    }),
    "call-workflow-1": L.callWorkflow("Run Extraction Worker",
      "Processes one unit; a crash continues to finalize, which treats a missing result as unknown: " + LINKS.EXTRACTION,
      "EXTRACTION", jp("$.steps.script-2.result.worker_input"), { "strategy": "automatic" }),
    "storage-6": L.storage("get", "Re-Read Unit After Worker",
      "Fresh read before finalize. Writers: this workflow, Queue - Replay Unit and Intake " + LINKS.INTAKE,
      "Project", unitKey("$.steps.loop-1.value.unit_id"), { "default_value": obj({}) }),
    "script-3": L.script("Finalize Unit",
      "Idempotent: writes only while this run owns the claim; maps worker status; stop-the-batch rule.",
      "queue-supervisor/script-3__finalize-unit.js", [
        ["fresh_unit", jp("$.steps.storage-6.value", obj({}))],
        ["worker_response", jp("$.steps.call-workflow-1.response", obj({}))],
        ["expected_unit_id", jp("$.steps.loop-1.value.unit_id")],
        ["run_id", jp("$.env.execution_log_url")],
      ]),
    "boolean-condition-3": L.booleanCondition("Finalize Changes Unit?", [[jp("$.steps.script-3.result.should_write"), true]]),
    "storage-7": L.storage("set", "Write Finalized Unit", "Stores the finalized unit.", "Project", unitKey("$.steps.loop-1.value.unit_id"), {
      "value": jp("$.steps.script-3.result.finalized_unit"),
    }),
    "boolean-condition-4": L.booleanCondition("Stop The Batch?", [[jp("$.steps.script-3.result.stop_batch"), true]]),
    "break-loop-1": L.breakLoop("Stop Batch"),
    "storage-8": L.storage("set", "Release Supervisor Lease", "Clears the lease at the end of the run.", "Project", KEYS.QUEUE_LEASE, {
      "value": jp("$.steps.script-1.result.released_lease"),
    }),
  },
  "structure": [
    L.N("trigger"),
    L.N("storage-1"),
    L.N("storage-2"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [
      L.N("storage-3"),
      L.LOOP("loop-1", [
        L.N("storage-4"),
        L.N("script-2"),
        L.IF("boolean-condition-2", [
          L.N("storage-5"),
          L.N("call-workflow-1"),
          L.N("storage-6"),
          L.N("script-3"),
          L.IF("boolean-condition-3", [L.N("storage-7")], []),
          L.IF("boolean-condition-4", [L.BREAK("break-loop-1", "loop-1")], []),
        ], []),
      ]),
      L.N("storage-8"),
    ], []),
  ],
};

// ----------------------------
// 8. Queue - Replay Unit
// ----------------------------

const replay = {
  "slug": "queue-replay",
  "file": "08-queue-replay-unit.json",
  "title": "[DEMO] Queue - Replay Unit",
  "description": "Protected operator webhook. Resets one unit to staged when that is safe; an unknown outcome needs operator_confirmed_checked. Replay is safe by construction because the worker always finds before it creates.",
  "steps": {
    "trigger": L.webhookTrigger("Receive Replay Request", "replay_csrf_token"),
    "storage-1": L.storage("get", "Read Unit To Replay",
      "Writers: this workflow, Intake and Queue - Supervisor " + LINKS.SUPERVISOR,
      "Project", unitKey("$.steps.trigger.body.unit_id"), { "default_value": obj({}) }),
    "script-1": L.script("Decide Replay",
      "Allowed statuses, stale-claim rule and operator confirmation for unknown outcomes.",
      "queue-replay/script-1__reset-unit.js", [
        ["unit", jp("$.steps.storage-1.value", obj({}))],
        ["unit_id", jp("$.steps.trigger.body.unit_id", str(""))],
        ["operator_confirmed_checked", jp("$.steps.trigger.body.operator_confirmed_checked", bool(false))],
        ["reason", jp("$.steps.trigger.body.reason", str(""))],
        ["stale_minutes", jp("$.config.queue_claim_stale_minutes", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("Replay Allowed?", [[jp("$.steps.script-1.result.should_write"), true]]),
    "storage-2": L.storage("set", "Write Reset Unit", "Stores the unit back as staged.", "Project", unitKey("$.steps.trigger.body.unit_id"), {
      "value": jp("$.steps.script-1.result.unit"),
    }),
    "trigger-reply-1": L.triggerReply("Reply To Operator", jp("$.steps.script-1.result.http_status"), jp("$.steps.script-1.result.response")),
  },
  "structure": [
    L.N("trigger"),
    L.N("storage-1"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [L.N("storage-2")], []),
    L.N("trigger-reply-1"),
  ],
};

// ----------------------------
// 9. Orders - Create With Reconciliation
// ----------------------------

const orders = {
  "slug": "orders",
  "file": "09-orders-create-with-reconciliation.json",
  "title": "[DEMO] Orders - Create With Reconciliation",
  "description": "Callable. Find-before-create by external reference, one non-idempotent create, and for an uncertain result (timeout, 5xx, unreadable reply) a wait plus read-only lookup with exact field comparison: confirmed created, confirmed absent, or still unknown (stop, do not replay).",
  "dependencies": ["SHARED_HTTP", "OPS_ERROR_HANDLER"],
  "steps": {
    "trigger": L.callableTrigger("Receive Order Request"),
    "call-workflow-1": callHop("Find Existing Order", "orders.lookup",
      obj({
        "action": str("orders.lookup"),
        "external_reference": jp("$.steps.trigger.data.external_reference"),
        "fault": str("none"),
        "request_key": jp("$.steps.trigger.data.external_reference"),
      }),
      { "idempotent": true, "requires_token": true, "business_reference": jp("$.steps.trigger.data.external_reference"), "correlation_id": jp("$.steps.trigger.data.correlation_id") }),
    "script-1": L.script("Decide Create",
      "already_exists / conflict / lookup_failed / create; builds the create request.",
      "orders-create-reconcile/script-1__decide-create.js", [
        ["lookup_contract", jp("$.steps.call-workflow-1.response", obj({}))],
        ["order", jp("$.steps.trigger.data.order", obj({}))],
        ["external_reference", jp("$.steps.trigger.data.external_reference", str(""))],
        ["create_fault", jp("$.steps.trigger.data.controls.create_fault", str("none"))],
        ["correlation_id", jp("$.steps.trigger.data.correlation_id", str(""))],
      ]),
    "boolean-condition-1": L.booleanCondition("Safe To Create?", [[jp("$.steps.script-1.result.should_create"), true]]),
    "call-workflow-2": callHop("Create Order (Not Idempotent)", "orders.create",
      jp("$.steps.script-1.result.create_request"),
      { "idempotent": false, "requires_token": true, "business_reference": jp("$.steps.trigger.data.external_reference"), "correlation_id": jp("$.steps.trigger.data.correlation_id") }),
    "boolean-condition-2": L.booleanCondition("Create Outcome Uncertain?", [[jp("$.steps.call-workflow-2.response.uncertain", bool(false)), true]]),
    "delay-1": L.delay("Wait Before Reconciliation", "Gives the provider time to settle before the read-only check.", int(10)),
    "call-workflow-3": callHop("Reconciliation Lookup", "orders.lookup",
      obj({
        "action": str("orders.lookup"),
        "external_reference": jp("$.steps.trigger.data.external_reference"),
        "fault": jp("$.steps.trigger.data.controls.reconcile_lookup_fault", str("none")),
        "request_key": jp("$.steps.trigger.data.external_reference"),
      }),
      { "idempotent": true, "requires_token": true, "business_reference": jp("$.steps.trigger.data.external_reference"), "correlation_id": jp("$.steps.trigger.data.correlation_id") }),
    "script-2": L.script("Reconcile Uncertain Write",
      "Exact field comparison: confirmed_created / confirmed_absent / still_unknown.",
      "orders-create-reconcile/script-2__reconcile-uncertain-write.js", [
        ["lookup_contract", jp("$.steps.call-workflow-3.response", obj({}))],
        ["create_contract", jp("$.steps.call-workflow-2.response", obj({}))],
        ["order", jp("$.steps.trigger.data.order", obj({}))],
        ["external_reference", jp("$.steps.trigger.data.external_reference", str(""))],
        ["correlation_id", jp("$.steps.trigger.data.correlation_id", str(""))],
      ]),
    "boolean-condition-3": L.booleanCondition("Order Finding To Record?", [
      [jp("$.steps.script-1.result.needs_alert"), true],
      [jp("$.steps.script-2.result.needs_alert", bool(false)), true],
    ], "Any"),
    "call-workflow-4": reportToOps("Record Order Finding", jp("$.steps.script-2.result.alert_entry", jp("$.steps.script-1.result.alert_entry"))),
    "script-3": L.script("Build Order Outcome",
      "One outcome for the worker, with do_not_replay and safe_to_replay.",
      "orders-create-reconcile/script-3__build-order-outcome.js", [
        ["decision", jp("$.steps.script-1.result")],
        ["create_contract", jp("$.steps.call-workflow-2.response", obj({}))],
        ["reconciliation", jp("$.steps.script-2.result", obj({}))],
      ]),
    "callable-workflow-response-1": L.callableResponse("Return Order Outcome", jp("$.steps.script-3.result.outcome")),
  },
  "structure": [
    L.N("trigger"),
    L.N("call-workflow-1"),
    L.N("script-1"),
    L.IF("boolean-condition-1", [
      L.N("call-workflow-2"),
      L.IF("boolean-condition-2", [L.N("delay-1"), L.N("call-workflow-3"), L.N("script-2")], []),
    ], []),
    L.IF("boolean-condition-3", [L.N("call-workflow-4")], []),
    L.N("script-3"),
    L.N("callable-workflow-response-1"),
  ],
};

module.exports = [mockProvider, authTokenLifecycle, intake, extraction, ops, sharedHttp, supervisor, replay, orders];
