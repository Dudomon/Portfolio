/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script converges every path of the extraction worker into one
 * stable result for the queue supervisor, and decides whether the worker
 * itself must record something.
 *
 * DESCRIPTION:
 * 0) Echoes unit_id and claim_id so the supervisor can trust the result.
 * 1) Status precedence: preparation stop, extraction stop (model
 *    lifecycle, provider, invalid data), enrichment rejection, then the
 *    order workflow's outcome.
 * 2) Recording rule: HTTP failures were recorded by the shared hop and
 *    order outcomes by the order workflow, so the worker records only its
 *    own findings: invalid data, configuration problems, and a model
 *    deprecation warning.
 *
 * EXTERNAL USAGE:
 * - input.order_outcome: result of the Orders - Create With
 *   Reconciliation workflow.
 *
 * EXPECTED INPUT:
 * - input.preparation: object.
 * - input.first_validation: object or {}.
 * - input.repair_validation: object or {} when no repair ran.
 * - input.enrichment: object or {}.
 * - input.order_outcome: object or {}.
 *
 * OUTPUT:
 * - "result": object { unit_id, claim_id, status, order_id, do_not_replay,
 *   message, validation_errors, attempts, model_lifecycle }.
 * - "needs_alert": boolean.
 * - "alert_entry": object, error contract for the Ops reporter.
 * -----------------------------------------------------------
 */

const SOURCE_WORKFLOW = "[DEMO] Extraction - LLM With Validation And Replay";
const SYSTEMIC_CLASSIFICATIONS = {
  "auth_unavailable": "auth_unavailable",
  "environment_mismatch": "environment_mismatch",
  "environment_not_configured": "environment_mismatch",
};

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalizeString(value) {
  if (typeof value !== "string") return "";
  return value.trim();
}

function joinErrors(errors) {
  return errors.map(function (error_text) { return String(error_text).replace(/\.$/, ""); }).join("; ");
}

function hasRun(step_output) {
  return isPlainObject(step_output) && Object.keys(step_output).length > 0;
}

exports.step = function (input) {
  const preparation = isPlainObject(input.preparation) ? input.preparation : {};
  const first_validation = isPlainObject(input.first_validation) ? input.first_validation : {};
  const repair_validation = isPlainObject(input.repair_validation) ? input.repair_validation : {};
  const enrichment = isPlainObject(input.enrichment) ? input.enrichment : {};
  const order_outcome = isPlainObject(input.order_outcome) ? input.order_outcome : {};
  const final_validation = hasRun(repair_validation) ? repair_validation : first_validation;
  const lifecycle = isPlainObject(final_validation.lifecycle) ? final_validation.lifecycle : {};

  const result = {
    "unit_id": normalizeString(preparation.unit_id),
    "claim_id": normalizeString(preparation.claim_id),
    "status": "technical_failure",
    "order_id": "",
    "do_not_replay": false,
    "message": "",
    "validation_errors": [],
    "attempts": Number.isInteger(final_validation.attempt) ? final_validation.attempt : 0,
    "model_lifecycle": {
      "model": normalizeString(lifecycle.model),
      "status": normalizeString(lifecycle.status) || "unknown",
      "provider_message": normalizeString(lifecycle.provider_message),
    },
  };
  let finding = { "error_type": "", "summary": "", "severity": "error", "operation": "llm.extract" };

  if (preparation.should_continue !== true) {
    result.status = normalizeString(preparation.stop_status) || "technical_failure";
    result.message = normalizeString(preparation.message) || "Preparation did not complete.";
    finding = { "error_type": result.status, "summary": result.message, "severity": "error", "operation": "prepare extraction" };
  } else if (final_validation.valid !== true) {
    const stop_reason = normalizeString(final_validation.stop_reason);
    result.validation_errors = Array.isArray(final_validation.errors) ? final_validation.errors : [];
    if (stop_reason === "model_retired") {
      result.status = "model_retired";
      result.message = result.validation_errors.join(" ");
    } else if (stop_reason === "invalid_data") {
      result.status = "invalid_data";
      result.message = "Extraction failed validation after " + String(result.attempts) + " attempt(s): " + joinErrors(result.validation_errors) + ".";
      finding = { "error_type": "invalid_data", "summary": result.message, "severity": "error", "operation": "llm.extract" };
    } else {
      const classification = normalizeString(final_validation.provider_classification);
      result.status = SYSTEMIC_CLASSIFICATIONS[classification] || "provider_failed";
      result.message = "Extraction stopped: " + (result.validation_errors.join(" ") || "provider failure") + ".";
    }
  } else if (enrichment.valid !== true) {
    result.status = "invalid_data";
    result.validation_errors = Array.isArray(enrichment.errors) ? enrichment.errors : [];
    result.message = "Order failed the post-enrichment check (" + normalizeString(enrichment.profile_id) + " profile): " + joinErrors(result.validation_errors) + ".";
    finding = { "error_type": "invalid_data", "summary": result.message, "severity": "error", "operation": "enrichment" };
  } else {
    result.status = normalizeString(order_outcome.status) || "still_unknown";
    result.order_id = normalizeString(order_outcome.order_id);
    result.do_not_replay = order_outcome.do_not_replay === true || !hasRun(order_outcome);
    result.message = normalizeString(order_outcome.message) || "Order workflow returned no outcome.";
  }

  // A deprecation is worth one warning when nothing else is being recorded.
  if (finding.error_type === "" && result.model_lifecycle.status === "deprecated") {
    finding = {
      "error_type": "model_deprecated",
      "summary": "Model is deprecated; plan the llm_model config change.",
      "severity": "warning",
      "operation": "llm.extract",
    };
  }

  const needs_alert = finding.error_type !== "";
  return {
    "result": result,
    "needs_alert": needs_alert,
    "alert_entry": {
      "source_workflow": SOURCE_WORKFLOW,
      "stage": "extraction_worker",
      "error_type": finding.error_type,
      "service": finding.error_type === "model_deprecated" ? "Acme LLM (" + result.model_lifecycle.model + ")" : "Extraction pipeline",
      "operation": finding.operation,
      "status_code": 0,
      "provider_message": finding.error_type === "model_deprecated" ? result.model_lifecycle.provider_message : "",
      "summary": finding.summary,
      "business_reference": result.unit_id,
      "correlation_id": normalizeString(preparation.correlation_id),
      "severity": finding.severity,
      "do_not_replay": false,
      "details": {},
    },
  };
};
