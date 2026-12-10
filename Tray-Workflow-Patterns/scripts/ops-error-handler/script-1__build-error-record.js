/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script is the single error-record builder: every failure in the
 * project becomes the same record with one readable sentence that names
 * the service, the status, the provider's message and the business
 * reference.
 *
 * DESCRIPTION:
 * 0) Normalizes the error contract sent by the caller (missing fields get
 *    explicit "unknown" wording instead of disappearing).
 * 1) Builds the sentence:
 *    "<service> <status phrase> during <operation> for <reference>:
 *     <provider message or summary>." plus a do-not-replay warning.
 * 2) Builds the record with trace links of the caller and this reporter.
 *
 * EXTERNAL USAGE:
 * - input.error: written by the caller from provider responses; its
 *   provider_message is quoted, never rewritten.
 *
 * EXPECTED INPUT:
 * - input.error: object, error contract (see README "Error contract").
 * - input.caller_execution_log_url: string, used when the contract has
 *   none (the shared hop passes its own caller's link inside the contract).
 * - input.reporter_execution_log_url: string.
 *
 * OUTPUT:
 * - "record": object, the stored error record.
 * -----------------------------------------------------------
 */

const MAX_TEXT_LENGTH = 400;
const SEVERITIES = ["error", "warning"];

// ----------------------------
// Helpers
// ----------------------------

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalizeString(value) {
  if (typeof value !== "string") return "";
  return value.replace(/\s+/g, " ").trim().slice(0, MAX_TEXT_LENGTH);
}

function stripFinalPeriod(text) {
  return text.replace(/[.\s]+$/, "");
}

function fnv1a32(text) {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, "0");
}

function statusPhrase(status_code, error_type) {
  if (status_code > 0) return "returned HTTP " + String(status_code);
  if (error_type !== "") return "failed with " + error_type.replace(/_/g, " ");
  return "failed";
}

function buildSentence(fields) {
  const detail = fields.provider_message !== "" ? fields.provider_message : fields.summary;
  const reference = fields.business_reference !== "" ? fields.business_reference : "no business reference";
  let sentence = fields.service + " " + statusPhrase(fields.status_code, fields.error_type)
    + " during " + fields.operation + " for " + reference;
  if (detail !== "") sentence += ": " + stripFinalPeriod(detail);
  sentence += ".";
  if (fields.do_not_replay) sentence += " Do not replay before checking the destination.";
  return sentence;
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const error = isPlainObject(input.error) ? input.error : {};
  const occurred_at = new Date().toISOString();

  const fields = {
    "source_workflow": normalizeString(error.source_workflow) || "unknown workflow",
    "stage": normalizeString(error.stage) || "unknown stage",
    "error_type": normalizeString(error.error_type),
    "service": normalizeString(error.service) || "Unknown service",
    "operation": normalizeString(error.operation) || "an unnamed operation",
    "status_code": Number.isInteger(error.status_code) ? error.status_code : 0,
    "provider_message": normalizeString(error.provider_message),
    "summary": normalizeString(error.summary),
    "business_reference": normalizeString(error.business_reference),
    "correlation_id": normalizeString(error.correlation_id),
    "severity": SEVERITIES.includes(normalizeString(error.severity)) ? normalizeString(error.severity) : "error",
    "do_not_replay": error.do_not_replay === true,
  };

  const record = {
    "record_id": "err-" + fnv1a32([fields.correlation_id, fields.stage, occurred_at, fields.summary].join("|")),
    "occurred_at": occurred_at,
    "severity": fields.severity,
    "message": buildSentence(fields),
    "source_workflow": fields.source_workflow,
    "stage": fields.stage,
    "error_type": fields.error_type || "unclassified",
    "service": fields.service,
    "operation": fields.operation,
    "status_code": fields.status_code,
    "provider_message": fields.provider_message,
    "business_reference": fields.business_reference,
    "correlation_id": fields.correlation_id,
    "do_not_replay": fields.do_not_replay,
    "caller_execution_log_url": normalizeString(error.caller_execution_log_url) || normalizeString(input.caller_execution_log_url),
    "reporter_execution_log_url": normalizeString(input.reporter_execution_log_url),
    "details": isPlainObject(error.details) ? error.details : {},
  };

  return { "record": record };
};
