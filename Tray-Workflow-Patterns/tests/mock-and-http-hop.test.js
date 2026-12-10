"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { S, createWorld, runHop, hopRequest, runAuth, callMock } = require("./sim");

const AUTH = { "authorization": "Bearer mock-test", "x-acme-environment": "demo" };

function mock(body, headers, state) {
  return S.mock.step({ body, "headers": headers || AUTH, "state": state || {}, "environment": "demo", "delay_seconds": "30" });
}

// ----------------------------
// Mock provider
// ----------------------------

test("mock: routing, unknown action 404, missing bearer 401, environment guard 409", () => {
  const login = mock({ "action": "auth.login", "client_id": "acme" }, { "x-acme-environment": "demo" });
  assert.equal(login.status_code, 200);
  assert.match(login.body.access_token, /^mock-/);
  assert.equal(login.body.expires_in, 3600);
  assert.equal(login.body.environment, "demo");
  assert.equal(mock({ "action": "nope" }).status_code, 404);
  assert.equal(mock({ "action": "orders.lookup", "external_reference": "x" }, { "x-acme-environment": "demo" }).status_code, 401);
  const mismatch = mock({ "action": "auth.login", "client_id": "acme" }, { "x-acme-environment": "prod" });
  assert.equal(mismatch.status_code, 409);
  assert.equal(mismatch.body.error.code, "environment_mismatch");
  assert.equal(mismatch.state_changed, false);
});

test("mock: llm.extract is deterministic: needs_repair is invalid on attempt 1 and valid with the replay marker", () => {
  const prompt = "rules\n<<<DOCUMENT\nPO Number: PO-1234\nSupplier: Northwind Fasteners\nDOCUMENT>>>";
  const first = mock({ "action": "llm.extract", "model": "acme-extract-v2", "attempt": 1, prompt, "behavior": "needs_repair" });
  assert.match(first.body.output_text, /^Here is the extracted order/);
  assert.match(first.body.output_text, /Northwind Fasteners Inc\./);
  const repaired = mock({ "action": "llm.extract", "model": "acme-extract-v2", "attempt": 2, "prompt": prompt + "\n\nVALIDATION ERRORS FROM PREVIOUS ATTEMPT:\n- x", "behavior": "needs_repair" });
  const answer = JSON.parse(repaired.body.output_text);
  assert.equal(answer.supplier_name.value, "Northwind Fasteners");
  assert.equal(answer.po_number.source, "PO Number: PO-1234");
  assert.equal(answer.currency.value, null);
});

test("mock: model lifecycle: retired 410 with message, deprecated warning, unknown 404", () => {
  const prompt = "<<<DOCUMENT\nPO Number: PO-1234\nDOCUMENT>>>";
  const retired = mock({ "action": "llm.extract", "model": "acme-extract-v0", "attempt": 1, prompt });
  assert.equal(retired.status_code, 410);
  assert.match(retired.body.error.message, /retired on 2026-10-01/);
  const deprecated = mock({ "action": "llm.extract", "model": "acme-extract-v1", "attempt": 1, prompt });
  assert.equal(deprecated.status_code, 200);
  assert.equal(deprecated.body.warnings[0].code, "model_deprecated");
  assert.equal(mock({ "action": "llm.extract", "model": "gpt-x", "attempt": 1, prompt }).status_code, 404);
});

test("mock: orders.create is not idempotent; faults write or do not write as documented", () => {
  const order = { "po_number": "PO-1234" };
  const create = (fault, state) => mock({ "action": "orders.create", "external_reference": "ref-1", order, fault }, AUTH, state);
  const normal = create("none");
  assert.equal(normal.status_code, 201);
  const second = create("none", normal.state);
  assert.equal(second.state.orders.length, 2, "duplicate create makes a second order");

  assert.equal(create("lost_response").status_code, 502);
  assert.equal(create("lost_response").state.orders.length, 1, "lost_response writes");
  assert.equal(create("server_error").state.orders.length, 0, "server_error does not write");
  assert.equal(create("reject").status_code, 422);
  const delayed = create("delay");
  assert.equal(delayed.should_delay, true);
  assert.equal(delayed.delay_seconds, 30);
  assert.equal(delayed.state.orders.length, 1, "delay writes before waiting");
  const malformed = create("malformed");
  assert.equal(typeof malformed.body, "string");
  assert.equal(malformed.state.orders.length, 1);

  const limited = create("rate_limited_once");
  assert.equal(limited.status_code, 429);
  assert.equal(create("rate_limited_once", limited.state).status_code, 201, "second call succeeds");
});

test("mock: lookup returns every order with the external reference", () => {
  const created = mock({ "action": "orders.create", "external_reference": "ref-9", "order": { "po_number": "PO-9999" } });
  const found = mock({ "action": "orders.lookup", "external_reference": "ref-9" }, AUTH, created.state);
  assert.equal(found.body.found, true);
  assert.equal(found.body.orders[0].order_id, created.body.order_id);
  assert.equal(mock({ "action": "orders.lookup", "external_reference": "ref-9", "fault": "server_error" }, AUTH, created.state).status_code, 503);
});

// ----------------------------
// Shared HTTP hop: classification and retry
// ----------------------------

function classify(response, transport_error, idempotent, loop_index) {
  return S.classify.step({ response, transport_error, "loop_index": loop_index || 0, "max_attempts": 3, idempotent, "expected_environment": "demo" });
}

test("hop: classification table", () => {
  const ok = classify({ "status_code": 200, "body": { "environment": "demo" } }, {}, true);
  assert.deepEqual([ok.ok, ok.classification, ok.should_break], [true, "success", true]);
  assert.equal(classify({ "status_code": 429, "body": {} }, {}, false).retryable, true, "429 retries even for writes");
  const read_5xx = classify({ "status_code": 503, "body": {} }, {}, true);
  assert.deepEqual([read_5xx.retryable, read_5xx.uncertain], [true, false]);
  const write_5xx = classify({ "status_code": 503, "body": {} }, {}, false);
  assert.deepEqual([write_5xx.retryable, write_5xx.uncertain, write_5xx.should_break], [false, true, true]);
  const read_timeout = classify({}, { "message": "ETIMEDOUT" }, true);
  assert.deepEqual([read_timeout.classification, read_timeout.retryable], ["timeout", true]);
  const write_timeout = classify({}, { "message": "Request timed out" }, false);
  assert.deepEqual([write_timeout.retryable, write_timeout.uncertain], [false, true]);
  const refused = classify({}, { "message": "connect ECONNREFUSED" }, false);
  assert.deepEqual([refused.classification, refused.retryable, refused.uncertain], ["connection_refused", true, false]);
  assert.equal(classify({ "status_code": 422, "body": { "error": { "message": "bad" } } }, {}, true).classification, "rejected");
  assert.equal(classify({ "status_code": 422, "body": { "error": { "message": "bad" } } }, {}, true).provider_message, "bad");
  assert.equal(classify({ "status_code": 200, "body": "<html>" }, {}, true).classification, "malformed_response");
  assert.equal(classify({ "status_code": 200, "body": { "environment": "prod" } }, {}, true).classification, "environment_mismatch");
  assert.equal(classify({ "status_code": 503, "body": {} }, {}, true, 2).should_break, true, "attempt budget used");
});

function withToken(world) {
  runAuth(world);
  assert.ok(world.storage.get("acme_mock_access_token").access_token.startsWith("mock-"));
  return world;
}

test("hop: 5xx on a read is retried and succeeds; nothing is recorded", () => {
  const world = withToken(createWorld());
  const contract = runHop(world, hopRequest("reference.list", { "action": "reference.list", "fault": "server_error_once", "request_key": "k1" }, true, true, "ref", "c1"));
  assert.equal(contract.ok, true);
  assert.equal(contract.attempts, 2);
  assert.equal(world.records.length, 0);
});

test("hop: retries are bounded and the failure is recorded exactly once with the provider message", () => {
  const world = withToken(createWorld());
  const contract = runHop(world, hopRequest("orders.lookup", { "action": "orders.lookup", "external_reference": "x", "fault": "server_error" }, true, true, "ref-7", "c7"));
  assert.equal(contract.ok, false);
  assert.equal(contract.attempts, 3);
  assert.equal(contract.failure_reported, true);
  assert.equal(world.http_attempts.filter((attempt) => attempt.operation === "orders.lookup").length, 3);
  assert.equal(world.records.length, 1);
  assert.equal(world.records[0].message, "Acme mock provider returned HTTP 503 during orders.lookup for ref-7: Order search is temporarily unavailable.");
});

test("hop: an uncertain write is returned to the caller and not recorded by the hop", () => {
  const world = withToken(createWorld());
  const body = { "action": "orders.create", "external_reference": "ref-8", "order": { "po_number": "PO-8888" }, "fault": "lost_response" };
  const contract = runHop(world, hopRequest("orders.create", body, false, true, "ref-8", "c8"));
  assert.deepEqual([contract.ok, contract.uncertain, contract.failure_reported, contract.attempts], [false, true, false, 1]);
  assert.equal(world.records.length, 0);
});

test("hop: refusals (environment not configured, no token, bad request) are recorded once and nothing is sent", () => {
  const no_env = createWorld({ "caller_environment": "" });
  const contract = runHop(no_env, hopRequest("auth.login", { "action": "auth.login", "client_id": "a" }, true, false, "r", "c"));
  assert.equal(contract.classification, "environment_not_configured");
  assert.equal(no_env.http_attempts.length, 0);
  assert.equal(no_env.records.length, 1);

  const no_token = createWorld();
  assert.equal(runHop(no_token, hopRequest("reference.list", { "action": "reference.list" }, true, true, "r", "c")).classification, "auth_unavailable");
  assert.equal(no_token.http_attempts.length, 0);

  const bad = createWorld();
  assert.equal(runHop(bad, hopRequest("orders.create", { "action": "orders.lookup" }, false, false, "r", "c")).classification, "invalid_request");
  const undeclared = S.prepareRequest.step({ "request": { "operation": "auth.login", "body": { "action": "auth.login" }, "context": { "correlation_id": "c" } }, "environment": "demo", "max_attempts": "3", "retry_delay_seconds": "2" });
  assert.match(undeclared.refusal.message, /declare whether/);
});

test("hop: environment guard: a project pointed at another environment's provider refuses", () => {
  const world = createWorld({ "provider_environment": "prod" });
  const contract = runHop(world, hopRequest("auth.login", { "action": "auth.login", "client_id": "a" }, true, false, "r", "c"));
  assert.equal(contract.classification, "environment_mismatch");
  assert.equal(contract.status_code, 409);
  assert.equal(world.http_attempts.length, 1, "not retried");
  assert.match(world.records[0].message, /environment_mismatch|does not match provider environment prod/);
});

test("hop: every caller receives the same contract keys", () => {
  const world = withToken(createWorld());
  const keys = (contract) => Object.keys(contract).sort();
  const ok = runHop(world, hopRequest("reference.list", { "action": "reference.list" }, true, true, "r", "c"));
  const refused = runHop(createWorld(), hopRequest("reference.list", { "action": "reference.list" }, true, true, "r", "c"));
  assert.deepEqual(keys(ok), keys(refused));
  assert.deepEqual(keys(ok), ["attempts", "body", "classification", "failure_reported", "message", "ok", "operation", "provider_message", "status_code", "uncertain"]);
});

test("mock state survives across calls in the simulation", () => {
  const world = withToken(createWorld());
  callMock(world, { "action": "orders.create", "external_reference": "r", "order": { "po_number": "PO-1111" } }, { "authorization": "Bearer mock-x", "x-acme-environment": "demo" });
  assert.equal(world.storage.get("acme_mock_provider_state").orders.length, 1);
});
