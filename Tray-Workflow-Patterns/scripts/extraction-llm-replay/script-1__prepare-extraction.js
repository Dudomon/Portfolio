/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script checks that one queue unit can be extracted and builds the
 * copy-only extraction prompt, the first LLM request and the reference
 * data request.
 *
 * DESCRIPTION:
 * 0) Validates the worker input (unit, claim, email body).
 * 1) Validates the model names from Config Data (llm_model and
 *    llm_fallback_model). Switching models is a config change only.
 * 2) Builds the prompt: copy values verbatim, quote the source line,
 *    return null for anything not in the document, JSON only.
 * 3) Builds attempt 1 and the reference.list request; forwards the demo
 *    fault controls to the mock provider.
 *
 * EXTERNAL USAGE:
 * - None (the email was validated by the intake).
 *
 * EXPECTED INPUT:
 * - input.worker_input: object { unit_id, claim_id, correlation_id, email }.
 * - input.model: string, Config Data llm_model.
 * - input.fallback_model: string, Config Data llm_fallback_model.
 *
 * OUTPUT:
 * - "should_continue": boolean.
 * - "stop_status": string, worker status when not continuing.
 * - "message": string.
 * - "unit_id", "claim_id", "correlation_id": string.
 * - "document_text": string, the only text values may come from.
 * - "sender_domain": string, selects the enrichment profile.
 * - "received_at": string, ISO timestamp of the email.
 * - "model", "fallback_model": string.
 * - "base_prompt": string.
 * - "llm_request": object, attempt 1 body.
 * - "reference_request": object, reference.list body.
 * - "controls": object, demo fault controls for the order stage.
 * -----------------------------------------------------------
 */

const MODEL_PATTERN = /^[a-z0-9][a-z0-9.-]{1,63}$/;
const DOCUMENT_START = "<<<DOCUMENT";
const DOCUMENT_END = "DOCUMENT>>>";

const PROMPT_RULES = [
  "You copy purchase-order fields out of the document below.",
  "Rules:",
  "1. Copy every value exactly as written in the document. Do not correct, complete, translate, convert or reformat it.",
  "2. For every value also return \"source\": the complete document line the value was copied from.",
  "3. If a field is not in the document, return {\"value\": null, \"source\": null}. Never guess or infer.",
  "4. Return one JSON object only: no prose, no code fences.",
  "Shape: {\"po_number\": F, \"supplier_name\": F, \"currency\": F, \"requested_delivery_date\": F, \"ship_to\": F,",
  "  \"lines\": [{\"sku\": F, \"description\": F, \"quantity\": F, \"unit_of_measure\": F, \"unit_price\": F}]}",
  "where F is {\"value\": string or null, \"source\": string or null}.",
].join("\n");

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

function buildPrompt(document_text) {
  return PROMPT_RULES + "\n\n" + DOCUMENT_START + "\n" + document_text + "\n" + DOCUMENT_END;
}

function stop(output, stop_status, message) {
  output.should_continue = false;
  output.stop_status = stop_status;
  output.message = message;
  output.llm_request = {};
  output.reference_request = {};
  return output;
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const worker_input = isPlainObject(input.worker_input) ? input.worker_input : {};
  const email = isPlainObject(worker_input.email) ? worker_input.email : {};
  const controls = isPlainObject(email.test_controls) ? email.test_controls : {};
  const output = {
    "should_continue": true,
    "stop_status": "",
    "message": "",
    "unit_id": normalizeString(worker_input.unit_id),
    "claim_id": normalizeString(worker_input.claim_id),
    "correlation_id": normalizeString(worker_input.correlation_id),
    "document_text": normalizeString(email.body_text),
    "sender_domain": normalizeString(email.sender_domain).toLowerCase(),
    "received_at": normalizeString(email.received_at),
    "model": normalizeString(input.model),
    "fallback_model": normalizeString(input.fallback_model),
    "base_prompt": "",
    "llm_request": {},
    "reference_request": {},
    "controls": {
      "create_fault": normalizeString(controls.create_fault) || "none",
      "reconcile_lookup_fault": normalizeString(controls.reconcile_lookup_fault) || "none",
    },
  };

  try {
    // ----------------------------
    // Worker Input
    // ----------------------------
    if (output.unit_id === "" || output.claim_id === "" || output.correlation_id === "") {
      return stop(output, "technical_failure", "Worker input is missing unit_id, claim_id or correlation_id.");
    }
    if (output.document_text === "") {
      return stop(output, "invalid_data", "Email body is empty; there is nothing to extract.");
    }
    if (Number.isNaN(Date.parse(output.received_at))) {
      return stop(output, "technical_failure", "Worker input has no valid received_at timestamp.");
    }

    // ----------------------------
    // Model Configuration
    // ----------------------------
    if (!MODEL_PATTERN.test(output.model)) {
      return stop(output, "technical_failure", "Config llm_model is missing or malformed.");
    }
    if (!MODEL_PATTERN.test(output.fallback_model)) {
      return stop(output, "technical_failure", "Config llm_fallback_model is missing or malformed.");
    }

    // ----------------------------
    // Requests
    // ----------------------------
    output.base_prompt = buildPrompt(output.document_text);
    output.llm_request = {
      "action": "llm.extract",
      "model": output.model,
      "attempt": 1,
      "prompt": output.base_prompt,
      "behavior": normalizeString(controls.llm_behavior) || "faithful",
      "fault": normalizeString(controls.llm_fault) || "none",
      "request_key": output.correlation_id + ":llm:1",
    };
    output.reference_request = {
      "action": "reference.list",
      "fault": normalizeString(controls.reference_fault) || "none",
      "request_key": output.correlation_id + ":reference",
    };
    output.message = "Ready to extract with " + output.model + ".";
    return output;
  } catch {
    return stop(output, "technical_failure", "Unexpected failure while preparing the extraction.");
  }
};
