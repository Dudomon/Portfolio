"use strict";
/*
 * Offline simulation of the workflow wiring. It calls the real script
 * files in the order the exports wire them (see generator/workflows) and
 * replaces Tray connectors with tiny in-memory stand-ins:
 *   storage        -> world.storage (a Map)
 *   http-client    -> the mock provider script, called in-process; a mock
 *                     delay longer than the hop timeout becomes a timeout
 *   call-workflow  -> a function call
 * It proves the scripts compose as designed. It does not prove Tray runs
 * the exports the same way; only a deployment can show that.
 */

const path = require("node:path");

const SCRIPTS = path.join(__dirname, "..", "scripts");
function load(relative) {
  return require(path.join(SCRIPTS, relative));
}

const S = {
  mock: load("mock-provider/script-1__route-mock-action.js"),
  expiry: load("auth-token-lifecycle/script-1__compute-token-expiry.js"),
  verify: load("intake-webhook-listener/script-1__verify-and-validate-event.js"),
  stage: load("intake-webhook-listener/script-2__stage-unit.js"),
  prepareExtraction: load("extraction-llm-replay/script-1__prepare-extraction.js"),
  validate: load("extraction-llm-replay/script-2__validate-and-ground.js"),
  enrich: load("extraction-llm-replay/script-4__enrich-and-recheck.js"),
  workerResult: load("extraction-llm-replay/script-5__build-worker-result.js"),
  buildRecord: load("ops-error-handler/script-1__build-error-record.js"),
  reporterResponse: load("ops-error-handler/script-2__build-reporter-response.js"),
  prepareRequest: load("shared-http-retry/script-1__prepare-request.js"),
  classify: load("shared-http-retry/script-2__classify-attempt.js"),
  contract: load("shared-http-retry/script-4__build-response-contract.js"),
  snapshot: load("queue-supervisor/script-1__take-snapshot.js"),
  claim: load("queue-supervisor/script-2__claim-unit.js"),
  finalize: load("queue-supervisor/script-3__finalize-unit.js"),
  reset: load("queue-replay/script-1__reset-unit.js"),
  decide: load("orders-create-reconcile/script-1__decide-create.js"),
  reconcile: load("orders-create-reconcile/script-2__reconcile-uncertain-write.js"),
  orderOutcome: load("orders-create-reconcile/script-3__build-order-outcome.js"),
};

const HOP_TIMEOUT_SECONDS = 20;
const TEST_SECRET = "intake-shared-value-for-tests-only";

function createWorld(overrides) {
  return Object.assign({
    "storage": new Map(),
    "records": [],
    "caller_environment": "demo",
    "provider_environment": "demo",
    "config": {
      "llm_model": "acme-extract-v2",
      "llm_fallback_model": "acme-extract-v2",
      "http_max_attempts": "3",
      "http_retry_delay_seconds": "2",
      "mock_delay_seconds": "30",
      "token_refresh_margin_seconds": "300",
      "queue_lease_minutes": "30",
      "queue_claim_stale_minutes": "60",
      "intake_shared_secret": TEST_SECRET,
    },
    "http_attempts": [],
    "run_counter": 0,
  }, overrides || {});
}

// ----------------------------
// [DEMO] Ops - Error Handler And Alert
// ----------------------------
function runOps(world, error, caller_execution_log_url) {
  const built = S.buildRecord.step({ error, caller_execution_log_url, "reporter_execution_log_url": "ops-run" });
  world.records.push(built.record);
  return S.reporterResponse.step({ "record": built.record, "primary_error": null }).response;
}

// ----------------------------
// [DEMO] Mock Provider API (called over "HTTP")
// ----------------------------
function callMock(world, body, headers) {
  const reply = S.mock.step({
    body,
    headers,
    "state": world.storage.get("acme_mock_provider_state") || {},
    "environment": world.provider_environment,
    "delay_seconds": world.config.mock_delay_seconds,
  });
  if (reply.state_changed) world.storage.set("acme_mock_provider_state", reply.state);
  return reply;
}

// ----------------------------
// [DEMO] Shared - HTTP Request With Retry
// ----------------------------
function runHop(world, request) {
  const token_record = world.storage.get("acme_mock_access_token") || { "access_token": "" };
  const preparation = S.prepareRequest.step({
    request,
    token_record,
    "environment": world.caller_environment,
    "max_attempts": world.config.http_max_attempts,
    "retry_delay_seconds": world.config.http_retry_delay_seconds,
  });
  let received = {};
  let transport = {};
  if (preparation.should_send) {
    for (let loop_index = 0; loop_index < 50; loop_index += 1) {
      const headers = {
        "x-acme-environment": preparation.environment,
        "authorization": "Bearer " + (token_record.access_token || ""),
        "correlation_id": preparation.correlation_id,
      };
      const reply = callMock(world, preparation.request_body, headers);
      world.http_attempts.push({ "operation": preparation.operation, "status_code": reply.status_code });
      const common = {
        loop_index,
        "max_attempts": preparation.max_attempts,
        "idempotent": preparation.idempotent,
        "expected_environment": preparation.environment,
      };
      if (reply.should_delay && reply.delay_seconds > HOP_TIMEOUT_SECONDS) {
        transport = S.classify.step(Object.assign({ "response": {}, "transport_error": { "message": "ETIMEDOUT: request timed out" } }, common));
        if (transport.should_break) break;
      } else {
        received = S.classify.step(Object.assign({ "response": { "status_code": reply.status_code, "body": reply.body }, "transport_error": {} }, common));
        if (received.should_break) break;
      }
    }
  }
  const built = S.contract.step({ preparation, received, transport });
  if (built.needs_report) runOps(world, built.error_record_input, "hop-run");
  return built.contract;
}

function hopRequest(operation, body, idempotent, requires_token, business_reference, correlation_id) {
  return {
    operation,
    body,
    idempotent,
    requires_token,
    "context": { "source_workflow": "sim", business_reference, correlation_id, "execution_log_url": "caller-run" },
  };
}

// ----------------------------
// [DEMO] Auth - Token Lifecycle
// ----------------------------
function runAuth(world) {
  const login = runHop(world, hopRequest("auth.login", { "action": "auth.login", "client_id": "acme-supply-demo" }, true, false, "mock-provider-token", "auth-run"));
  const computed = S.expiry.step({ "login_contract": login, "margin_seconds": world.config.token_refresh_margin_seconds });
  if (computed.should_continue) world.storage.set("acme_mock_access_token", computed.token_record);
  else if (computed.needs_alert) runOps(world, computed.alert_entry, "auth-run");
  return computed;
}

// ----------------------------
// [DEMO] Intake - Webhook Listener
// ----------------------------
function runIntake(world, headers, body) {
  const verified = S.verify.step({ headers, body, "expected_secret": world.config.intake_shared_secret });
  let staged = null;
  if (verified.route === "email.received") {
    const unit_key = "acme_queue_unit_" + verified.unit_id;
    staged = S.stage.step({
      "existing_unit": world.storage.get(unit_key) || {},
      "unit_id": verified.unit_id,
      "email": verified.email,
      "correlation_id": verified.correlation_id,
      "reply_body": verified.reply_body,
    });
    if (staged.should_write) {
      world.storage.set(unit_key, staged.unit);
      if (staged.is_new) world.storage.set("acme_queue_index", (world.storage.get("acme_queue_index") || []).concat([verified.unit_id]));
    }
  } else if (verified.route === "email.bounced") {
    runOps(world, verified.bounce_alert, "intake-run");
  }
  return {
    "status": staged ? staged.http_status : verified.http_status,
    "body": staged ? staged.reply_body : verified.reply_body,
  };
}

// ----------------------------
// [DEMO] Orders - Create With Reconciliation
// ----------------------------
function runOrders(world, data) {
  const lookup_body = (fault) => ({ "action": "orders.lookup", "external_reference": data.external_reference, fault, "request_key": data.external_reference });
  const lookup = runHop(world, hopRequest("orders.lookup", lookup_body("none"), true, true, data.external_reference, data.correlation_id));
  const decision = S.decide.step({
    "lookup_contract": lookup,
    "order": data.order,
    "external_reference": data.external_reference,
    "create_fault": data.controls.create_fault,
    "correlation_id": data.correlation_id,
  });
  let create = {};
  let reconciliation = {};
  if (decision.should_create) {
    create = runHop(world, hopRequest("orders.create", decision.create_request, false, true, data.external_reference, data.correlation_id));
    if (create.uncertain === true) {
      const second_lookup = runHop(world, hopRequest("orders.lookup", lookup_body(data.controls.reconcile_lookup_fault), true, true, data.external_reference, data.correlation_id));
      reconciliation = S.reconcile.step({
        "lookup_contract": second_lookup,
        "create_contract": create,
        "order": data.order,
        "external_reference": data.external_reference,
        "correlation_id": data.correlation_id,
      });
    }
  }
  if (decision.needs_alert || reconciliation.needs_alert === true) {
    runOps(world, Object.keys(reconciliation).length > 0 ? reconciliation.alert_entry : decision.alert_entry, "orders-run");
  }
  return S.orderOutcome.step({ decision, "create_contract": create, reconciliation }).outcome;
}

// ----------------------------
// [DEMO] Extraction - LLM With Validation And Replay (worker)
// ----------------------------
function runWorker(world, worker_input) {
  const preparation = S.prepareExtraction.step({ worker_input, "model": world.config.llm_model, "fallback_model": world.config.llm_fallback_model });
  let first = {};
  let repair = {};
  let enrichment = {};
  let order_outcome = {};
  if (preparation.should_continue) {
    const hop = (operation, body) => runHop(world, hopRequest(operation, body, true, true, preparation.unit_id, preparation.correlation_id));
    const reference = hop("reference.list", preparation.reference_request);
    const llm_first = hop("llm.extract", preparation.llm_request);
    first = S.validate.step({
      "llm_contract": llm_first, "reference_contract": reference, "document_text": preparation.document_text,
      "sent_request": preparation.llm_request, "base_prompt": preparation.base_prompt, "fallback_model": preparation.fallback_model,
    });
    if (first.needs_repair) {
      const llm_repair = hop("llm.extract", first.repair_request);
      repair = S.validate.step({
        "llm_contract": llm_repair, "reference_contract": reference, "document_text": preparation.document_text,
        "sent_request": first.repair_request, "base_prompt": preparation.base_prompt, "fallback_model": preparation.fallback_model,
      });
    }
    const final_validation = Object.keys(repair).length > 0 ? repair : first;
    if (final_validation.valid === true) {
      enrichment = S.enrich.step({
        "extraction": final_validation.extraction, "sender_domain": preparation.sender_domain,
        "received_at": preparation.received_at, "reference_contract": reference, "unit_id": preparation.unit_id,
      });
      if (enrichment.valid) {
        order_outcome = runOrders(world, {
          "order": enrichment.order, "external_reference": enrichment.external_reference,
          "controls": preparation.controls, "correlation_id": preparation.correlation_id,
        });
      }
    }
  }
  const built = S.workerResult.step({ preparation, "first_validation": first, "repair_validation": repair, enrichment, order_outcome });
  if (built.needs_alert) runOps(world, built.alert_entry, "worker-run");
  return built.result;
}

// ----------------------------
// [DEMO] Queue - Supervisor
// ----------------------------
function runSupervisor(world, options) {
  world.run_counter += 1;
  const run_id = "supervisor-run-" + String(world.run_counter);
  const worker = (options && options.worker) || runWorker;
  const snapshot = S.snapshot.step({
    "index": world.storage.get("acme_queue_index") || [],
    "lease": world.storage.get("acme_queue_supervisor_lease") || {},
    "lease_minutes": world.config.queue_lease_minutes,
    run_id,
  });
  const processed = [];
  if (!snapshot.should_run) return { snapshot, processed };
  world.storage.set("acme_queue_supervisor_lease", snapshot.lease);
  for (const item of snapshot.snapshot) {
    const unit_key = "acme_queue_unit_" + item.unit_id;
    const claimed = S.claim.step({ "unit": world.storage.get(unit_key) || {}, "expected_unit_id": item.unit_id, run_id });
    if (!claimed.should_process) continue;
    world.storage.set(unit_key, claimed.claimed_unit);
    let worker_response = {};
    try {
      worker_response = worker(world, claimed.worker_input);
    } catch {
      worker_response = {};
    }
    const finalized = S.finalize.step({
      "fresh_unit": world.storage.get(unit_key) || {}, worker_response, "expected_unit_id": item.unit_id, run_id,
    });
    if (finalized.should_write) world.storage.set(unit_key, finalized.finalized_unit);
    processed.push({ "unit_id": item.unit_id, "status": finalized.unit_status, "worker_status": worker_response.status || "" });
    if (finalized.stop_batch) break;
  }
  world.storage.set("acme_queue_supervisor_lease", snapshot.released_lease);
  return { snapshot, processed };
}

// ----------------------------
// [DEMO] Queue - Replay Unit
// ----------------------------
function runReplay(world, body) {
  const unit_key = "acme_queue_unit_" + body.unit_id;
  const decided = S.reset.step({
    "unit": world.storage.get(unit_key) || {},
    "unit_id": body.unit_id,
    "operator_confirmed_checked": body.operator_confirmed_checked === true,
    "reason": body.reason || "",
    "stale_minutes": world.config.queue_claim_stale_minutes,
  });
  if (decided.should_write) world.storage.set(unit_key, decided.unit);
  return { "status": decided.http_status, "body": decided.response };
}

function mockOrders(world) {
  const state = world.storage.get("acme_mock_provider_state") || {};
  return Array.isArray(state.orders) ? state.orders : [];
}

module.exports = {
  S, TEST_SECRET, createWorld, runOps, runHop, hopRequest, runAuth, runIntake,
  runOrders, runWorker, runSupervisor, runReplay, mockOrders, callMock,
};
