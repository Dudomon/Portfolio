"use strict";
/*
 * Scenario tests through the offline wiring simulation (tests/sim.js):
 * webhook fixture -> intake -> queue -> supervisor -> worker -> orders,
 * with every outbound call going through the shared HTTP hop to the mock.
 */

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { TEST_SECRET, createWorld, runAuth, runIntake, runSupervisor, runReplay, mockOrders } = require("./sim");

const FIXTURES = path.join(__dirname, "..", "fixtures", "webhook");
const SECRET_HEADER = "x-acme-intake-secret";

function fixture(name) {
  return JSON.parse(fs.readFileSync(path.join(FIXTURES, name), "utf8"));
}

function send(world, entry) {
  const headers = Object.assign({}, entry.headers);
  if (entry.auth_case === "valid_secret") headers[SECRET_HEADER] = TEST_SECRET;
  if (entry.auth_case === "wrong_secret") headers[SECRET_HEADER] = "wrong-" + TEST_SECRET;
  return runIntake(world, headers, entry.body);
}

function readyWorld(overrides) {
  const world = createWorld(overrides);
  runAuth(world);
  return world;
}

function unit(world, unit_id) {
  return world.storage.get("acme_queue_unit_" + unit_id);
}

test("every webhook fixture gets its documented reply", () => {
  for (const name of fs.readdirSync(FIXTURES).filter((file) => file.endsWith(".json"))) {
    const entry = fixture(name);
    const reply = send(readyWorld(), entry);
    assert.equal(reply.status, entry.expected.http_status, name);
    assert.equal(reply.body.code, entry.expected.code, name);
  }
});

test("fixtures with an expected worker status reach it through the whole pipeline", () => {
  for (const name of fs.readdirSync(FIXTURES).filter((file) => file.endsWith(".json"))) {
    const entry = fixture(name);
    if (!entry.expected.worker_status) continue;
    const world = readyWorld();
    send(world, entry);
    const run = runSupervisor(world);
    assert.equal(run.processed.length, 1, name);
    assert.equal(run.processed[0].worker_status, entry.expected.worker_status, name + " " + JSON.stringify(world.records.map((record) => record.message)));
  }
});

test("happy path: one order, unit done, nothing recorded, lease released", () => {
  const world = readyWorld();
  send(world, fixture("valid-email-received.json"));
  runSupervisor(world);
  const stored = unit(world, "email-msg-1001");
  assert.equal(stored.status, "done");
  assert.match(stored.result.order_id, /^ORD-/);
  assert.equal(mockOrders(world).length, 1);
  assert.equal(mockOrders(world)[0].order.ship_to_code, "SPR-DOCK-4", "profile override applied");
  assert.equal(mockOrders(world)[0].order.order_total, 85);
  assert.equal(world.records.length, 0);
  assert.equal(world.storage.get("acme_queue_supervisor_lease").holder, "");
});

test("self-repair: attempt 1 rejected for an improved value and prose, attempt 2 accepted", () => {
  const world = readyWorld();
  send(world, fixture("valid-needs-self-repair.json"));
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1002").status, "done");
  const llm_calls = world.http_attempts.filter((attempt) => attempt.operation === "llm.extract");
  assert.equal(llm_calls.length, 2);
  assert.equal(world.records.length, 0);
});

test("self-repair is bounded: an always-invalid model fails the unit after 2 attempts with one record", () => {
  const world = readyWorld();
  const entry = fixture("valid-needs-self-repair.json");
  entry.body.data.test_controls = { "llm_behavior": "always_invalid" };
  send(world, entry);
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1002").status, "failed_permanent");
  assert.equal(world.http_attempts.filter((attempt) => attempt.operation === "llm.extract").length, 2);
  assert.equal(world.records.length, 1);
  assert.match(world.records[0].message, /^Extraction pipeline failed with invalid data during llm\.extract for email-msg-1002: /);
  assert.equal(mockOrders(world).length, 0);
});

test("lost response: the write happened, reconciliation confirms it, no duplicate, nothing recorded", () => {
  const world = readyWorld();
  send(world, fixture("fault-lost-response.json"));
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1004").status, "done");
  assert.equal(mockOrders(world).length, 1);
  assert.equal(world.records.length, 0);
});

test("429 once: retried by the hop, order created once", () => {
  const world = readyWorld();
  send(world, fixture("fault-rate-limited-once.json"));
  runSupervisor(world);
  const creates = world.http_attempts.filter((attempt) => attempt.operation === "orders.create").map((attempt) => attempt.status_code);
  assert.deepEqual(creates, [429, 201]);
  assert.equal(mockOrders(world).length, 1);
});

test("5xx on create: confirmed absent, recorded once, unit retryable; replay creates exactly one order", () => {
  const world = readyWorld();
  const entry = fixture("fault-lost-response.json");
  entry.body.data.test_controls = { "create_fault": "server_error" };
  send(world, entry);
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1004").status, "failed_retryable");
  assert.equal(mockOrders(world).length, 0);
  assert.equal(world.records.length, 1);
  assert.equal(world.records[0].message, "Acme order API returned HTTP 503 during orders.create for acme-order-email-msg-1004: orders.create ended with server error (Order service is temporarily unavailable); reconciliation confirmed no order was created, so a retry is safe.");

  // The provider recovers (the stored demo control is cleared), then replay.
  const stored = unit(world, "email-msg-1004");
  stored.payload.email.test_controls.create_fault = "none";
  assert.equal(runReplay(world, { "unit_id": "email-msg-1004" }).status, 200);
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1004").status, "done");
  assert.equal(mockOrders(world).length, 1);
});

test("still unknown: stop the batch, record once with do-not-replay, later units stay staged", () => {
  const world = readyWorld();
  send(world, fixture("fault-still-unknown.json"));
  send(world, fixture("valid-email-received.json"));
  const run = runSupervisor(world);
  assert.deepEqual(run.processed.map((item) => item.status), ["needs_review"]);
  assert.equal(unit(world, "email-msg-1005").status, "needs_review");
  assert.equal(unit(world, "email-msg-1005").result.do_not_replay, true);
  assert.equal(unit(world, "email-msg-1001").status, "staged", "batch stopped before this unit");

  const unknown_records = world.records.filter((record) => record.stage === "order_reconciliation");
  assert.equal(unknown_records.length, 1);
  assert.match(unknown_records[0].message, /Do not replay before checking the destination\.$/);
  assert.equal(mockOrders(world).length, 1, "the timed-out create did write");

  // Replay is refused until an operator confirms the destination was checked;
  // after that, find-before-create finds the order instead of duplicating it.
  assert.equal(runReplay(world, { "unit_id": "email-msg-1005" }).status, 409);
  assert.equal(runReplay(world, { "unit_id": "email-msg-1005", "operator_confirmed_checked": true }).status, 200);
  const rerun = runSupervisor(world);
  assert.deepEqual(rerun.processed.map((item) => item.worker_status), ["already_exists", "order_created"]);
  assert.equal(mockOrders(world).length, 2, "one order per unit, no duplicate");
});

test("retired model: the hop records the provider's message once, the worker does not repeat it, the batch stops", () => {
  const world = readyWorld();
  world.config.llm_model = "acme-extract-v0";
  send(world, fixture("valid-email-received.json"));
  send(world, fixture("valid-globex-enrichment.json"));
  const run = runSupervisor(world);
  assert.deepEqual(run.processed.map((item) => item.worker_status), ["model_retired"]);
  assert.equal(world.records.length, 1);
  assert.equal(world.records[0].message, "Acme mock provider returned HTTP 410 during llm.extract for email-msg-1001: Model acme-extract-v0 was retired on 2026-10-01 and no longer accepts requests; use acme-extract-v2.");
  assert.match(unit(world, "email-msg-1001").result.message, /Set llm_model to acme-extract-v2/);
});

test("deprecated model: order created and one warning record", () => {
  const world = readyWorld();
  world.config.llm_model = "acme-extract-v1";
  send(world, fixture("valid-email-received.json"));
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1001").status, "done");
  assert.equal(world.records.length, 1);
  assert.equal(world.records[0].severity, "warning");
  assert.match(world.records[0].message, /deprecated and will be retired on 2027-03-31/);
});

test("environment guard: a demo project pointed at a prod provider stops before any write", () => {
  const world = createWorld();
  world.provider_environment = "prod";
  send(world, fixture("valid-email-received.json"));
  runAuth(world);
  const run = runSupervisor(world);
  assert.deepEqual(run.processed.map((item) => item.worker_status), ["auth_unavailable"]);
  assert.equal(mockOrders(world).length, 0);
  assert.ok(world.records.some((record) => record.error_type === "environment_mismatch"));
});

test("no token: the hop refuses, one record per refused call, nothing sent", () => {
  const world = createWorld();
  send(world, fixture("valid-email-received.json"));
  runSupervisor(world);
  assert.equal(unit(world, "email-msg-1001").status, "failed_retryable");
  assert.equal(world.http_attempts.length, 0);
  assert.ok(world.records.every((record) => record.error_type === "auth_unavailable"));
});

test("duplicate event while in progress is not applied; a second supervisor waits for the lease", () => {
  const world = readyWorld();
  send(world, fixture("valid-email-received.json"));
  let nested_reply = null;
  let nested_run = null;
  runSupervisor(world, {
    "worker": (inner_world, worker_input) => {
      nested_reply = send(inner_world, fixture("valid-email-received.json"));
      nested_run = runSupervisor(inner_world);
      return { "unit_id": worker_input.unit_id, "claim_id": worker_input.claim_id, "status": "order_created", "order_id": "ORD-X" };
    },
  });
  assert.equal(nested_reply.body.code, "already_in_progress");
  assert.equal(nested_run.snapshot.should_run, false);
  assert.equal(unit(world, "email-msg-1001").status, "done");
});
