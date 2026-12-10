/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script builds the one response contract every caller of the shared
 * HTTP hop receives, and decides whether this hop records the failure.
 *
 * DESCRIPTION:
 * 0) Picks the final attempt: the received and transport classifiers keep
 *    their last output across loop iterations, so the higher attempt wins.
 * 1) Builds { ok, status_code, body, classification, uncertain, attempts,
 *    provider_message, failure_reported, message }.
 * 2) Ownership rule: a definitive failure (or a refusal) is recorded here,
 *    once, and callers never record it again. An uncertain write is NOT
 *    recorded here: the caller owns reconciliation and records its outcome.
 *
 * EXTERNAL USAGE:
 * - input.received / input.transport: classifier outputs derived from the
 *   provider responses.
 *
 * EXPECTED INPUT:
 * - input.preparation: object, output of the prepare step.
 * - input.received: object, last received-response classification or {}.
 * - input.transport: object, last transport-failure classification or {}.
 *
 * OUTPUT:
 * - "contract": object, returned to the caller.
 * - "needs_report": boolean.
 * - "error_record_input": object, error contract for the Ops reporter.
 * -----------------------------------------------------------
 */

const SERVICE_NAME = "Acme mock provider";

// ----------------------------
// Helpers
// ----------------------------

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalizeString(value) {
  if (typeof value !== "string") return "";
  return value.trim();
}

function attemptOf(classification) {
  return Number.isInteger(classification.attempt) ? classification.attempt : 0;
}

function pickFinalAttempt(received, transport) {
  if (attemptOf(received) === 0 && attemptOf(transport) === 0) return null;
  return attemptOf(received) >= attemptOf(transport) ? received : transport;
}

function describe(contract, operation) {
  if (contract.ok) return operation + " succeeded after " + String(contract.attempts) + " attempt(s).";
  const status_text = contract.status_code > 0 ? "HTTP " + String(contract.status_code) : contract.classification.replace(/_/g, " ");
  const retry_text = contract.attempts > 1 ? " after " + String(contract.attempts) + " attempts" : "";
  const uncertain_text = contract.uncertain ? " The write may have happened; the caller must reconcile before any retry." : "";
  return operation + " failed with " + status_text + retry_text + "." + uncertain_text;
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const preparation = isPlainObject(input.preparation) ? input.preparation : {};
  const received = isPlainObject(input.received) ? input.received : {};
  const transport = isPlainObject(input.transport) ? input.transport : {};
  const context = isPlainObject(preparation.context) ? preparation.context : {};
  const operation = normalizeString(preparation.operation);

  const contract = {
    "ok": false,
    "operation": operation,
    "status_code": 0,
    "body": {},
    "classification": "",
    "uncertain": false,
    "attempts": 0,
    "provider_message": "",
    "failure_reported": false,
    "message": "",
  };

  if (preparation.should_send !== true) {
    const refusal = isPlainObject(preparation.refusal) ? preparation.refusal : {};
    contract.classification = normalizeString(refusal.classification) || "invalid_request";
    contract.message = "Request not sent: " + (normalizeString(refusal.message) || "the request was refused.");
  } else {
    const final_attempt = pickFinalAttempt(received, transport);
    if (final_attempt === null) {
      contract.classification = "transport_error";
      contract.uncertain = preparation.idempotent !== true;
      contract.message = "No attempt result is available for " + operation + ".";
    } else {
      contract.ok = final_attempt.ok === true;
      contract.status_code = typeof final_attempt.status_code === "number" ? final_attempt.status_code : 0;
      contract.body = final_attempt.body === undefined ? {} : final_attempt.body;
      contract.classification = normalizeString(final_attempt.classification);
      contract.uncertain = final_attempt.uncertain === true;
      contract.attempts = attemptOf(final_attempt);
      contract.provider_message = normalizeString(final_attempt.provider_message);
      contract.message = describe(contract, operation);
    }
  }

  const needs_report = !contract.ok && !contract.uncertain;
  contract.failure_reported = needs_report;

  return {
    "contract": contract,
    "needs_report": needs_report,
    "error_record_input": {
      "source_workflow": normalizeString(context.source_workflow),
      "stage": "http:" + operation,
      "error_type": contract.classification,
      "service": SERVICE_NAME,
      "operation": operation,
      "status_code": contract.status_code,
      "provider_message": contract.provider_message,
      "summary": contract.message,
      "business_reference": normalizeString(context.business_reference),
      "correlation_id": normalizeString(context.correlation_id),
      "caller_execution_log_url": normalizeString(context.execution_log_url),
      "severity": "error",
      "do_not_replay": false,
      "details": { "attempts": contract.attempts },
    },
  };
};
