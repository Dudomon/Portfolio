"use strict";
/*
 * Offline evaluation set: every file in fixtures/eval is a document, a
 * recorded model answer and the expected outcome. The answer is replayed
 * through the same validation and enrichment scripts the workflow embeds,
 * against the destination lists served by the mock provider. A change to
 * the prompt, a mapping table or a profile is tested like code.
 */

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { S } = require("./sim");

const EVAL_DIR = path.join(__dirname, "..", "fixtures", "eval");

function referenceContract() {
  const reply = S.mock.step({ "body": { "action": "reference.list" }, "headers": { "authorization": "Bearer mock-eval", "x-acme-environment": "demo" }, "state": {}, "environment": "demo", "delay_seconds": "30" });
  return { "ok": true, "status_code": reply.status_code, "body": reply.body, "classification": "success" };
}

function llmContract(output_text, attempt, extra_body) {
  return { "ok": true, "status_code": 200, "classification": "success", "provider_message": "", "body": Object.assign({ "attempt": attempt, "output_text": output_text, "warnings": [] }, extra_body || {}) };
}

function sentRequest(attempt) {
  return { "action": "llm.extract", "model": "acme-extract-v2", attempt, "prompt": "base", "request_key": "corr:llm:" + String(attempt) };
}

function validate(document_text, output_text, attempt, contract_override) {
  return S.validate.step({
    "llm_contract": contract_override || llmContract(output_text, attempt || 1),
    "reference_contract": referenceContract(),
    document_text,
    "sent_request": sentRequest(attempt || 1),
    "base_prompt": "base",
    "fallback_model": "acme-extract-v2",
  });
}

const cases = fs.readdirSync(EVAL_DIR).filter((name) => name.endsWith(".json")).sort()
  .map((name) => JSON.parse(fs.readFileSync(path.join(EVAL_DIR, name), "utf8")));

test("evaluation set is present", () => {
  assert.ok(cases.length >= 12);
});

for (const entry of cases) {
  test("eval " + entry.name + ": " + entry.description, () => {
    const output_text = entry.model_output_text !== undefined ? entry.model_output_text : JSON.stringify(entry.model_output);
    const result = validate(entry.document, output_text, 1);
    const expect = entry.expect;

    assert.equal(result.valid, expect.valid, JSON.stringify(result.errors));
    for (const fragment of expect.errors_include || []) {
      assert.ok(result.errors.some((error) => error.includes(fragment)), "missing error '" + fragment + "' in " + JSON.stringify(result.errors));
    }
    if (!expect.valid) {
      assert.equal(result.needs_repair, true, "attempt 1 with data errors plans one repair");
      assert.ok(result.repair_request.prompt.includes("VALIDATION ERRORS FROM PREVIOUS ATTEMPT"));
      return;
    }
    for (const [field, value] of Object.entries(expect.extraction || {})) assert.equal(result.extraction[field], value, field);
    if (expect.line_units) assert.deepEqual(result.extraction.lines.map((line) => line.unit_code), expect.line_units);

    if (expect.enrichment) {
      const enriched = S.enrich.step({
        "extraction": result.extraction, "sender_domain": entry.sender_domain, "received_at": entry.received_at,
        "reference_contract": referenceContract(), "unit_id": "email-eval",
      });
      assert.equal(enriched.valid, expect.enrichment.valid, JSON.stringify(enriched.errors));
      for (const fragment of expect.enrichment.errors_include || []) {
        assert.ok(enriched.errors.some((error) => error.includes(fragment)), "missing enrichment error '" + fragment + "' in " + JSON.stringify(enriched.errors));
      }
      for (const [field, value] of Object.entries(expect.enrichment.order || {})) assert.deepEqual(enriched.order[field], value, field);
      for (const rule of expect.enrichment.rules || []) {
        assert.ok(enriched.enrichment_log.some((log) => log.rule === rule), "rule " + rule + " not applied");
      }
    }
  });
}

// ----------------------------
// Validation behavior outside the data set
// ----------------------------

const DOC = "PO Number: PO-10023\nSupplier: Northwind Fasteners\nItems:\n- SKU A-1 | Thing | qty 2 | unit each | price 1.00";
const GOOD = JSON.stringify({
  "po_number": { "value": "PO-10023", "source": "PO Number: PO-10023" },
  "supplier_name": { "value": "Northwind Fasteners", "source": "Supplier: Northwind Fasteners" },
  "currency": { "value": null, "source": null },
  "requested_delivery_date": { "value": null, "source": null },
  "ship_to": { "value": null, "source": null },
  "lines": [{
    "sku": { "value": "A-1", "source": "SKU A-1 | Thing | qty 2 | unit each | price 1.00" },
    "description": { "value": "Thing", "source": "SKU A-1 | Thing | qty 2 | unit each | price 1.00" },
    "quantity": { "value": "2", "source": "SKU A-1 | Thing | qty 2 | unit each | price 1.00" },
    "unit_of_measure": { "value": "each", "source": "SKU A-1 | Thing | qty 2 | unit each | price 1.00" },
    "unit_price": { "value": "1.00", "source": "SKU A-1 | Thing | qty 2 | unit each | price 1.00" },
  }],
});

test("self-repair is bounded: attempt 2 with errors stops and reports, no third attempt", () => {
  const broken = GOOD.replace("\"value\":\"Northwind Fasteners\"", "\"value\":\"Northwind Fasteners Ltd\"");
  assert.notEqual(broken, GOOD);
  const first = validate(DOC, broken, 1);
  assert.equal(first.needs_repair, true);
  assert.equal(first.repair_request.attempt, 2);
  assert.equal(first.repair_request.request_key, "corr:llm:2");
  const second = validate(DOC, broken, 2);
  assert.equal(second.valid, false);
  assert.equal(second.needs_repair, false);
  assert.equal(second.stop_reason, "invalid_data");
  assert.deepEqual(second.repair_request, {});
});

test("model lifecycle: retired model stops with the provider's message and names the fallback", () => {
  const retired = {
    "ok": false, "status_code": 410, "classification": "rejected",
    "provider_message": "Model acme-extract-v0 was retired on 2026-10-01 and no longer accepts requests; use acme-extract-v2.",
    "body": { "error": { "code": "model_retired", "message": "x" } },
  };
  const result = validate(DOC, "", 1, retired);
  assert.equal(result.stop_reason, "model_retired");
  assert.equal(result.lifecycle.status, "retired");
  assert.match(result.errors[0], /retired on 2026-10-01.*Set llm_model to acme-extract-v2/);
  assert.equal(result.needs_repair, false);
});

test("model lifecycle: deprecation warning is carried through a valid result", () => {
  const contract = llmContract(GOOD, 1, { "warnings": [{ "code": "model_deprecated", "message": "Model acme-extract-v1 is deprecated." }] });
  const result = validate(DOC, GOOD, 1, contract);
  assert.equal(result.valid, true);
  assert.equal(result.lifecycle.status, "deprecated");
  assert.equal(result.lifecycle.provider_message, "Model acme-extract-v1 is deprecated.");
});

test("a stale answer for a different attempt is refused", () => {
  const result = validate(DOC, GOOD, 2, llmContract(GOOD, 1));
  assert.equal(result.stop_reason, "provider_failed");
});

test("enrichment order is fixed: fallback, then derived date, then override", () => {
  const extraction = validate(DOC, GOOD, 1).extraction;
  const enriched = S.enrich.step({ extraction, "sender_domain": "northwind.example", "received_at": "2026-12-01T10:00:00Z", "reference_contract": referenceContract(), "unit_id": "email-x" });
  assert.equal(enriched.valid, true, JSON.stringify(enriched.errors));
  assert.deepEqual(enriched.enrichment_log.map((log) => [log.step, log.field, log.after]), [
    [1, "currency", "USD"],
    [1, "ship_to_code", "SPR-DOCK-1"],
    [2, "requested_delivery_date", "2026-12-15"],
    [3, "ship_to_code", "SPR-DOCK-4"],
  ]);
  assert.equal(enriched.external_reference, "acme-order-email-x");
});

test("worker result: status precedence and the worker records only its own findings", () => {
  const preparation = { "should_continue": true, "unit_id": "email-1", "claim_id": "run-1", "correlation_id": "c" };
  const valid = { "valid": true, "attempt": 1, "lifecycle": { "model": "acme-extract-v2", "status": "active", "provider_message": "" } };

  const created = S.workerResult.step({ preparation, "first_validation": valid, "repair_validation": {}, "enrichment": { "valid": true }, "order_outcome": { "status": "order_created", "order_id": "ORD-1" } });
  assert.deepEqual([created.result.status, created.result.order_id, created.needs_alert], ["order_created", "ORD-1", false]);
  assert.equal(created.result.claim_id, "run-1");

  const invalid = S.workerResult.step({ preparation, "first_validation": { "valid": false, "attempt": 1 }, "repair_validation": { "valid": false, "attempt": 2, "stop_reason": "invalid_data", "errors": ["e1"] }, "enrichment": {}, "order_outcome": {} });
  assert.deepEqual([invalid.result.status, invalid.result.attempts, invalid.needs_alert], ["invalid_data", 2, true]);

  const retired = S.workerResult.step({ preparation, "first_validation": { "valid": false, "attempt": 1, "stop_reason": "model_retired", "errors": ["gone"] }, "repair_validation": {}, "enrichment": {}, "order_outcome": {} });
  assert.deepEqual([retired.result.status, retired.needs_alert], ["model_retired", false], "the hop already recorded the 410");

  const no_token = S.workerResult.step({ preparation, "first_validation": { "valid": false, "attempt": 1, "stop_reason": "reference_failed", "provider_classification": "auth_unavailable" }, "repair_validation": {}, "enrichment": {}, "order_outcome": {} });
  assert.equal(no_token.result.status, "auth_unavailable");

  const deprecated = S.workerResult.step({ preparation, "first_validation": Object.assign({}, valid, { "lifecycle": { "model": "acme-extract-v1", "status": "deprecated", "provider_message": "Deprecated." } }), "repair_validation": {}, "enrichment": { "valid": true }, "order_outcome": { "status": "order_created" } });
  assert.deepEqual([deprecated.needs_alert, deprecated.alert_entry.severity, deprecated.alert_entry.provider_message], [true, "warning", "Deprecated."]);
});

test("prepare: the prompt forbids invention and embeds the document between markers", () => {
  const prepared = S.prepareExtraction.step({
    "worker_input": { "unit_id": "email-1", "claim_id": "run-1", "correlation_id": "c", "email": { "body_text": DOC, "received_at": "2026-12-01T10:00:00Z", "sender_domain": "northwind.example" } },
    "model": "acme-extract-v2", "fallback_model": "acme-extract-v2",
  });
  assert.equal(prepared.should_continue, true);
  assert.match(prepared.base_prompt, /Never guess or infer/);
  assert.match(prepared.base_prompt, /<<<DOCUMENT\n[\s\S]*\nDOCUMENT>>>$/);
  assert.equal(prepared.llm_request.model, "acme-extract-v2");
  const bad_model = S.prepareExtraction.step({ "worker_input": { "unit_id": "e", "claim_id": "r", "correlation_id": "c", "email": { "body_text": "x", "received_at": "2026-12-01T10:00:00Z" } }, "model": "", "fallback_model": "acme-extract-v2" });
  assert.match(bad_model.message, /llm_model/);
});
