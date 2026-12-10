"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { S } = require("./sim");

// ----------------------------
// Queue: snapshot, claim, finalize, replay
// ----------------------------

test("snapshot: dedups the index, keeps order, ignores junk, and respects a live lease", (t) => {
  t.mock.timers.enable({ "apis": ["Date"], "now": Date.parse("2026-12-09T12:00:00Z") });
  const taken = S.snapshot.step({ "index": ["email-a", "email-b", "email-a", "bad id", 7], "lease": {}, "lease_minutes": "30", "run_id": "run-1" });
  assert.equal(taken.should_run, true);
  assert.deepEqual(taken.snapshot, [{ "unit_id": "email-a" }, { "unit_id": "email-b" }]);
  assert.equal(taken.lease.expires_at_epoch_ms, Date.parse("2026-12-09T12:30:00Z"));

  const blocked = S.snapshot.step({ "index": ["email-a"], "lease": taken.lease, "lease_minutes": "30", "run_id": "run-2" });
  assert.equal(blocked.should_run, false);
  assert.deepEqual(blocked.snapshot, []);

  t.mock.timers.tick(31 * 60000);
  assert.equal(S.snapshot.step({ "index": [], "lease": taken.lease, "lease_minutes": "30", "run_id": "run-2" }).should_run, true, "expired lease is taken over");
});

test("claim: only staged units are claimed; the claim column is set", () => {
  const unit = { "unit_id": "email-a", "status": "staged", "attempts": 0, "payload": { "email": { "body_text": "x" } }, "correlation_id": "c" };
  const claimed = S.claim.step({ unit, "expected_unit_id": "email-a", "run_id": "run-1" });
  assert.equal(claimed.should_process, true);
  assert.deepEqual([claimed.claimed_unit.status, claimed.claimed_unit.claim_id, claimed.claimed_unit.attempts], ["in_progress", "run-1", 1]);
  assert.equal(claimed.worker_input.claim_id, "run-1");
  for (const status of ["in_progress", "done", "needs_review"]) {
    assert.equal(S.claim.step({ "unit": Object.assign({}, unit, { status }), "expected_unit_id": "email-a", "run_id": "run-1" }).should_process, false);
  }
  assert.equal(S.claim.step({ "unit": {}, "expected_unit_id": "email-a", "run_id": "run-1" }).skip_reason, "unit_not_found");
});

test("finalize: status mapping, stop-the-batch rule, and idempotency", () => {
  const in_progress = { "unit_id": "email-a", "status": "in_progress", "claim_id": "run-1", "history": [] };
  const finalize = (worker_response, fresh_unit) => S.finalize.step({ "fresh_unit": fresh_unit || in_progress, worker_response, "expected_unit_id": "email-a", "run_id": "run-1" });
  const response = (status, extra) => Object.assign({ "unit_id": "email-a", "claim_id": "run-1", status }, extra || {});

  const expectations = [
    ["order_created", "done", false], ["confirmed_created", "done", false], ["already_exists", "done", false],
    ["confirmed_absent", "failed_retryable", false], ["invalid_data", "failed_permanent", false],
    ["still_unknown", "needs_review", true], ["conflict", "needs_review", true],
    ["model_retired", "failed_retryable", true], ["auth_unavailable", "failed_retryable", true], ["environment_mismatch", "failed_retryable", true],
  ];
  for (const [worker_status, unit_status, stop] of expectations) {
    const result = finalize(response(worker_status));
    assert.deepEqual([result.unit_status, result.stop_batch, result.should_write], [unit_status, stop, true], worker_status);
  }

  const stale = finalize(response("order_created", { "claim_id": "run-0" }));
  assert.deepEqual([stale.unit_status, stale.stop_batch], ["needs_review", true], "a result for another claim is not trusted");
  assert.deepEqual([finalize({}).unit_status, finalize({}).stop_batch], ["needs_review", true], "a crashed worker is an unknown outcome");

  const done = finalize(response("order_created")).finalized_unit;
  const again = finalize(response("order_created"), done);
  assert.equal(again.should_write, false, "finalizing a finalized unit changes nothing");
  assert.equal(finalize(response("order_created"), Object.assign({}, in_progress, { "claim_id": "run-9" })).should_write, false, "claim owned by another run");
});

test("replay: allowed statuses, stale claims, and operator confirmation for unknown outcomes", (t) => {
  t.mock.timers.enable({ "apis": ["Date"], "now": Date.parse("2026-12-09T12:00:00Z") });
  const unit = (status, extra) => Object.assign({ "unit_id": "email-a", status, "claim_id": "run-1", "history": [] }, extra || {});
  const replay = (stored, confirmed) => S.reset.step({ "unit": stored, "unit_id": "email-a", "operator_confirmed_checked": confirmed === true, "reason": "test", "stale_minutes": "60" });

  for (const status of ["failed_retryable", "failed_permanent"]) {
    const result = replay(unit(status));
    assert.deepEqual([result.should_write, result.http_status, result.unit.status, result.unit.claim_id], [true, 200, "staged", ""], status);
  }
  assert.equal(replay(unit("done")).http_status, 409);
  assert.equal(replay(unit("staged")).http_status, 409);
  assert.equal(replay(unit("needs_review")).http_status, 409);
  assert.equal(replay(unit("needs_review"), true).http_status, 200);
  assert.equal(replay(unit("in_progress", { "claimed_at": "2026-12-09T11:30:00Z" })).http_status, 409, "live claim");
  assert.equal(replay(unit("in_progress", { "claimed_at": "2026-12-09T10:30:00Z" })).http_status, 200, "stale claim");
  assert.equal(S.reset.step({ "unit": {}, "unit_id": "email-z", "stale_minutes": "60" }).response.message, "Unit not found.");
});

// ----------------------------
// Orders: find-before-create, reconciliation, outcome
// ----------------------------

const ORDER = {
  "po_number": "PO-10023", "supplier_name": "Northwind Fasteners", "currency": "USD", "requested_delivery_date": "2027-01-15", "ship_to_code": "SPR-DOCK-4",
  "lines": [{ "sku": "NW-BOLT-M8", "description": "M8 hex bolt, zinc", "quantity": 500, "unit_code": "EA", "unit_price": 0.12, "line_total": 60 }],
  "order_total": 60,
};
const lookup = (orders) => ({ "ok": true, "status_code": 200, "body": { "found": orders.length > 0, orders } });

test("find-before-create: create, already_exists, conflict, lookup_failed", () => {
  const decide = (contract, order) => S.decide.step({ "lookup_contract": contract, "order": order || ORDER, "external_reference": "acme-order-email-a", "create_fault": "none", "correlation_id": "c" });
  const create = decide(lookup([]));
  assert.deepEqual([create.should_create, create.decision, create.create_request.external_reference], [true, "create", "acme-order-email-a"]);
  const exists = decide(lookup([{ "order_id": "ORD-1", "order": ORDER }]));
  assert.deepEqual([exists.should_create, exists.decision, exists.existing_order_id], [false, "already_exists", "ORD-1"]);
  const different = decide(lookup([{ "order_id": "ORD-1", "order": Object.assign({}, ORDER, { "order_total": 60.01 }) }]));
  assert.deepEqual([different.decision, different.needs_alert, different.alert_entry.do_not_replay], ["conflict", true, true]);
  assert.equal(decide(lookup([{ "order_id": "ORD-1", "order": ORDER }, { "order_id": "ORD-2", "order": ORDER }])).decision, "conflict");
  const failed = decide({ "ok": false });
  assert.deepEqual([failed.should_create, failed.decision, failed.needs_alert], [false, "lookup_failed", false]);
});

test("reconciliation: exact comparison gives confirmed_created / confirmed_absent / still_unknown", () => {
  const create_contract = { "ok": false, "uncertain": true, "status_code": 502, "classification": "server_error", "provider_message": "Upstream connection closed." };
  const reconcile = (contract) => S.reconcile.step({ "lookup_contract": contract, create_contract, "order": ORDER, "external_reference": "acme-order-email-a", "correlation_id": "c" });

  const created = reconcile(lookup([{ "order_id": "ORD-7", "order": ORDER }]));
  assert.deepEqual([created.outcome, created.order_id, created.needs_alert], ["confirmed_created", "ORD-7", false]);
  const absent = reconcile(lookup([]));
  assert.deepEqual([absent.outcome, absent.safe_to_retry, absent.needs_alert, absent.alert_entry.do_not_replay], ["confirmed_absent", true, true, false]);
  const changed_line = JSON.parse(JSON.stringify(ORDER));
  changed_line.lines[0].quantity = 499;
  const mismatch = reconcile(lookup([{ "order_id": "ORD-7", "order": changed_line }]));
  assert.deepEqual([mismatch.outcome, mismatch.alert_entry.do_not_replay], ["still_unknown", true]);
  const lookup_failed = reconcile({ "ok": false });
  assert.equal(lookup_failed.outcome, "still_unknown");
  assert.equal(lookup_failed.alert_entry.status_code, 502);
});

test("order outcome: one shape for every path", () => {
  const outcome = (decision, create_contract, reconciliation) => S.orderOutcome.step({ decision, "create_contract": create_contract || {}, "reconciliation": reconciliation || {} }).outcome;
  assert.equal(outcome({ "decision": "create" }, { "ok": true, "body": { "order_id": "ORD-1" } }).status, "order_created");
  assert.equal(outcome({ "decision": "create" }, { "ok": false, "classification": "rejected" }).status, "order_rejected");
  assert.equal(outcome({ "decision": "create" }, { "ok": false, "classification": "rate_limited" }).status, "provider_failed");
  assert.equal(outcome({ "decision": "create" }, { "ok": false, "uncertain": true }, { "outcome": "confirmed_absent" }).safe_to_replay, true);
  assert.equal(outcome({ "decision": "create" }, { "ok": false, "uncertain": true }, {}).status, "still_unknown");
  assert.equal(outcome({ "decision": "conflict" }).do_not_replay, true);
  const keys = Object.keys(outcome({ "decision": "already_exists", "existing_order_id": "ORD-1" })).sort();
  assert.deepEqual(keys, ["do_not_replay", "message", "order_id", "safe_to_replay", "status"]);
});

// ----------------------------
// Ops: one record builder, fallback sink
// ----------------------------

test("record builder: one sentence naming service, status, provider message and business reference", () => {
  const record = S.buildRecord.step({
    "error": {
      "source_workflow": "[DEMO] Shared - HTTP Request With Retry", "stage": "http:orders.create", "error_type": "server_error",
      "service": "Acme mock provider", "operation": "orders.create", "status_code": 503,
      "provider_message": "Order service is temporarily unavailable.", "summary": "ignored when a provider message exists",
      "business_reference": "acme-order-email-msg-1", "correlation_id": "c1", "severity": "error", "do_not_replay": true,
    },
    "caller_execution_log_url": "caller", "reporter_execution_log_url": "reporter",
  }).record;
  assert.equal(record.message, "Acme mock provider returned HTTP 503 during orders.create for acme-order-email-msg-1: Order service is temporarily unavailable. Do not replay before checking the destination.");
  assert.match(record.record_id, /^err-[0-9a-f]{8}$/);
  assert.equal(record.caller_execution_log_url, "caller");
});

test("record builder: non-HTTP failures and missing fields still give one readable sentence", () => {
  const record = S.buildRecord.step({ "error": { "service": "Extraction pipeline", "operation": "llm.extract", "error_type": "invalid_data", "summary": "Extraction failed validation after 2 attempt(s): x." } }).record;
  assert.equal(record.message, "Extraction pipeline failed with invalid data during llm.extract for no business reference: Extraction failed validation after 2 attempt(s): x.");
  const empty = S.buildRecord.step({ "error": "not an object" }).record;
  assert.equal(empty.message, "Unknown service failed during an unnamed operation for no business reference.");
  assert.equal(empty.severity, "error");
});

test("reporter response says which sink holds the record", () => {
  const record = { "record_id": "err-1", "message": "m" };
  assert.equal(S.reporterResponse.step({ record, "primary_error": null }).response.sink, "primary");
  assert.equal(S.reporterResponse.step({ record, "primary_error": { "message": "storage unavailable" } }).response.sink, "fallback");
});
