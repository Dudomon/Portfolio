"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { S, TEST_SECRET } = require("./sim");

const SECRET_HEADER = "x-acme-intake-secret";
const FIXTURES = path.join(__dirname, "..", "fixtures", "webhook");

function fixture(name) {
  return JSON.parse(fs.readFileSync(path.join(FIXTURES, name), "utf8"));
}

function headersFor(entry) {
  const headers = Object.assign({}, entry.headers);
  if (entry.auth_case === "valid_secret") headers[SECRET_HEADER] = TEST_SECRET;
  if (entry.auth_case === "wrong_secret") headers[SECRET_HEADER] = TEST_SECRET + "-wrong";
  return headers;
}

function verify(entry, expected_secret) {
  return S.verify.step({ "headers": headersFor(entry), "body": entry.body, "expected_secret": expected_secret === undefined ? TEST_SECRET : expected_secret });
}

const REPLY_KEYS = ["code", "correlation_id", "errors", "event_id", "message", "status", "unit_id"];

// ----------------------------
// Header check
// ----------------------------

test("intake: correct shared secret is accepted (202) with a stable reply body", () => {
  const result = verify(fixture("valid-email-received.json"));
  assert.equal(result.http_status, 202);
  assert.equal(result.route, "email.received");
  assert.equal(result.unit_id, "email-msg-1001");
  assert.equal(result.correlation_id, "demo-valid-001");
  assert.deepEqual(Object.keys(result.reply_body).sort(), REPLY_KEYS);
  assert.equal(result.email.sender_domain, "northwind.example");
});

test("intake: wrong and missing secrets get 401 and route nowhere", () => {
  for (const name of ["wrong-secret.json", "missing-secret.json"]) {
    const result = verify(fixture(name));
    assert.equal(result.http_status, 401, name);
    assert.equal(result.reply_body.code, "unauthorized");
    assert.equal(result.route, "none");
    assert.deepEqual(Object.keys(result.reply_body).sort(), REPLY_KEYS);
  }
});

test("intake: header names are case-insensitive", () => {
  const entry = fixture("valid-email-received.json");
  const result = S.verify.step({ "headers": { "X-Acme-Intake-Secret": TEST_SECRET }, "body": entry.body, "expected_secret": TEST_SECRET });
  assert.equal(result.http_status, 202);
});

test("intake: blank configured secret fails closed with 503, even with a header", () => {
  const result = verify(fixture("valid-email-received.json"), "");
  assert.equal(result.http_status, 503);
  assert.equal(result.reply_body.code, "intake_misconfigured");
});

// ----------------------------
// Payload validation
// ----------------------------

test("intake: invalid payload gets 400 with one error per field", () => {
  const result = verify(fixture("invalid-payload.json"));
  assert.equal(result.http_status, 400);
  assert.equal(result.reply_body.code, "invalid_payload");
  const fields = result.reply_body.errors.map((error) => error.field).sort();
  assert.deepEqual(fields, ["data", "event_id", "event_type", "occurred_at"]);
  assert.equal(result.reply_body.event_id, "", "an invalid event_id is not echoed");
});

test("intake: email.received data rules (sender address, empty body, oversized body)", () => {
  const entry = fixture("valid-email-received.json");
  const bad = JSON.parse(JSON.stringify(entry.body));
  bad.data.from = "not-an-address";
  bad.data.body_text = "   ";
  let result = S.verify.step({ "headers": headersFor(entry), "body": bad, "expected_secret": TEST_SECRET });
  assert.equal(result.http_status, 400);
  assert.deepEqual(result.reply_body.errors.map((error) => error.field).sort(), ["data.body_text", "data.from"]);

  bad.data.from = "orders@northwind.example";
  bad.data.body_text = "x".repeat(20001);
  result = S.verify.step({ "headers": headersFor(entry), "body": bad, "expected_secret": TEST_SECRET });
  assert.match(result.reply_body.errors[0].issue, /at most 20000/);
});

test("intake: unknown demo controls fall back to no fault", () => {
  const entry = fixture("valid-email-received.json");
  const body = JSON.parse(JSON.stringify(entry.body));
  body.data.test_controls = { "create_fault": "drop_database", "llm_behavior": "needs_repair" };
  const result = S.verify.step({ "headers": headersFor(entry), body, "expected_secret": TEST_SECRET });
  assert.equal(result.email.test_controls.create_fault, "none");
  assert.equal(result.email.test_controls.llm_behavior, "needs_repair");
});

test("intake: bounce becomes a warning record input, not a queue unit", () => {
  const result = verify(fixture("email-bounced.json"));
  assert.equal(result.http_status, 202);
  assert.equal(result.route, "email.bounced");
  assert.equal(result.bounce_alert.severity, "warning");
  assert.equal(result.bounce_alert.provider_message, "Mailbox full");
  assert.equal(result.unit_id, "");
});

// ----------------------------
// Staging (upsert)
// ----------------------------

test("staging: new unit is staged and indexed; a staged unit is refreshed; in-progress and done units are never overwritten", () => {
  const email = { "event_id": "evt-1", "message_id": "msg-1", "body_text": "x" };
  const created = S.stage.step({ "existing_unit": {}, "unit_id": "email-msg-1", email, "correlation_id": "c1", "reply_body": {} });
  assert.equal(created.should_write, true);
  assert.equal(created.is_new, true);
  assert.equal(created.unit.status, "staged");
  assert.equal(created.reply_body.code, "staged");

  const refreshed = S.stage.step({ "existing_unit": created.unit, "unit_id": "email-msg-1", "email": Object.assign({}, email, { "event_id": "evt-2" }), "correlation_id": "c2", "reply_body": {} });
  assert.equal(refreshed.should_write, true);
  assert.equal(refreshed.is_new, false);
  assert.equal(refreshed.unit.payload.email.event_id, "evt-2");

  for (const status of ["in_progress", "done", "failed_retryable", "needs_review"]) {
    const existing = Object.assign({}, created.unit, { status });
    const result = S.stage.step({ "existing_unit": existing, "unit_id": "email-msg-1", email, "correlation_id": "c3", "reply_body": {} });
    assert.equal(result.should_write, false, status);
    assert.equal(result.http_status, 202);
    assert.equal(result.reply_body.code, status === "in_progress" ? "already_in_progress" : "already_handled");
  }
});

// ----------------------------
// Expiry math
// ----------------------------

test("auth: absolute expiry and usable_until = obtained + expires_in - margin", (t) => {
  t.mock.timers.enable({ "apis": ["Date"], "now": Date.parse("2026-12-09T12:00:00.000Z") });
  const result = S.expiry.step({
    "login_contract": { "ok": true, "status_code": 200, "classification": "success", "body": { access_token: "mock-abc", "expires_in": 3600 } },
    "margin_seconds": "300",
  });
  assert.equal(result.should_continue, true);
  assert.equal(result.token_record.obtained_at, "2026-12-09T12:00:00.000Z");
  assert.equal(result.token_record.expires_at, "2026-12-09T13:00:00.000Z");
  assert.equal(result.token_record.usable_until, "2026-12-09T12:55:00.000Z");
  assert.equal(result.token_record.usable_until_epoch_ms, Date.parse("2026-12-09T12:55:00.000Z"));
  assert.ok(!JSON.stringify(result.meta).includes("mock-abc"), "meta must not carry the token");
});

test("auth: margin not shorter than lifetime, bad margin, missing fields", () => {
  const ok_contract = (body) => ({ "ok": true, "status_code": 200, body });
  assert.match(S.expiry.step({ "login_contract": ok_contract({ access_token: "mock-a", "expires_in": 300 }), "margin_seconds": "300" }).message, /never be usable/);
  assert.match(S.expiry.step({ "login_contract": ok_contract({ access_token: "mock-a", "expires_in": 3600 }), "margin_seconds": "-5" }).message, /between 0 and 3600/);
  assert.match(S.expiry.step({ "login_contract": ok_contract({ "expires_in": 3600 }), "margin_seconds": "0" }).message, /no access_token/);
  const failed = S.expiry.step({ "login_contract": ok_contract({ access_token: "mock-a", "expires_in": "soon" }), "margin_seconds": "0" });
  assert.equal(failed.should_continue, false);
  assert.equal(failed.needs_alert, true);
  assert.deepEqual(Object.keys(failed.token_record).sort(), Object.keys(S.expiry.step({ "login_contract": ok_contract({ access_token: "mock-a", "expires_in": 60 }), "margin_seconds": "0" }).token_record).sort());
});

test("auth: an HTTP failure already recorded by the hop is not recorded again", () => {
  const reported = S.expiry.step({ "login_contract": { "ok": false, "status_code": 503, "classification": "server_error", "failure_reported": true }, "margin_seconds": "300" });
  assert.equal(reported.should_continue, false);
  assert.equal(reported.needs_alert, false);
  const uncertain = S.expiry.step({ "login_contract": { "ok": false, "status_code": 0, "failure_reported": false }, "margin_seconds": "300" });
  assert.equal(uncertain.needs_alert, true);
});
