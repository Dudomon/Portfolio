/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script validates a request handed to the shared HTTP hop, applies
 * the environment and token guards, and fixes the retry policy for it.
 *
 * DESCRIPTION:
 * 0) Environment guard: acme_environment must be configured and known.
 * 1) Validates operation, body.action and the idempotency declaration.
 * 2) Token guard: operations that need a token refuse to send when the
 *    stored token is missing or past usable_until.
 * 3) Reads the retry policy (max attempts, delay) from Config Data.
 *
 * EXTERNAL USAGE:
 * - input.token_record: Project storage value written by the Auth workflow;
 *   only its presence and expiry are read here.
 *
 * EXPECTED INPUT:
 * - input.request: object { operation, body, idempotent, requires_token,
 *   context { source_workflow, business_reference, correlation_id,
 *   execution_log_url } }.
 * - input.token_record: object.
 * - input.environment: string, Config Data acme_environment.
 * - input.max_attempts: string or number, Config Data http_max_attempts.
 * - input.retry_delay_seconds: string or number, Config Data
 *   http_retry_delay_seconds.
 *
 * OUTPUT:
 * - "should_send": boolean.
 * - "refusal": object { classification, message } (empty when sending).
 * - "operation": string.
 * - "request_body": object, sent unchanged.
 * - "idempotent": boolean.
 * - "max_attempts": number.
 * - "retry_delay_seconds": number.
 * - "environment": string.
 * - "correlation_id": string.
 * - "context": object, normalized caller context.
 * -----------------------------------------------------------
 */

const KNOWN_ENVIRONMENTS = ["demo", "test", "prod"];
const OPERATIONS = ["auth.login", "llm.extract", "reference.list", "orders.create", "orders.lookup"];
const MAX_ATTEMPTS_LIMIT = 5;
const MAX_DELAY_SECONDS = 30;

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

function parseInteger(value) {
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string" && /^\d+$/.test(value.trim())) return Number(value.trim());
  return null;
}

function normalizeContext(raw_context) {
  const context = isPlainObject(raw_context) ? raw_context : {};
  return {
    "source_workflow": normalizeString(context.source_workflow),
    "business_reference": normalizeString(context.business_reference),
    "correlation_id": normalizeString(context.correlation_id),
    "execution_log_url": normalizeString(context.execution_log_url),
  };
}

function refuse(output, classification, message) {
  output.should_send = false;
  output.refusal = { "classification": classification, "message": message };
  return output;
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const request = isPlainObject(input.request) ? input.request : {};
  const context = normalizeContext(request.context);
  const output = {
    "should_send": true,
    "refusal": { "classification": "", "message": "" },
    "operation": normalizeString(request.operation),
    "request_body": isPlainObject(request.body) ? request.body : {},
    "idempotent": request.idempotent === true,
    "max_attempts": 1,
    "retry_delay_seconds": 0,
    "environment": normalizeString(input.environment),
    "correlation_id": context.correlation_id,
    "context": context,
  };

  try {
    // ----------------------------
    // Environment Guard
    // ----------------------------
    if (!KNOWN_ENVIRONMENTS.includes(output.environment)) {
      return refuse(output, "environment_not_configured", "Config acme_environment must be one of " + KNOWN_ENVIRONMENTS.join(", ") + "; refusing to call the provider.");
    }

    // ----------------------------
    // Request Validation
    // ----------------------------
    if (!OPERATIONS.includes(output.operation)) {
      return refuse(output, "invalid_request", "Unknown operation " + (output.operation || "(empty)") + ".");
    }
    if (normalizeString(output.request_body.action) !== output.operation) {
      return refuse(output, "invalid_request", "body.action must equal the declared operation " + output.operation + ".");
    }
    if (typeof request.idempotent !== "boolean") {
      return refuse(output, "invalid_request", "The caller must declare whether " + output.operation + " is idempotent.");
    }
    if (output.correlation_id === "") {
      return refuse(output, "invalid_request", "context.correlation_id is required.");
    }

    // ----------------------------
    // Token Guard
    // ----------------------------
    if (request.requires_token === true) {
      const token_record = isPlainObject(input.token_record) ? input.token_record : {};
      const usable_until_epoch_ms = typeof token_record.usable_until_epoch_ms === "number" ? token_record.usable_until_epoch_ms : 0;
      if (normalizeString(token_record.access_token) === "") {
        return refuse(output, "auth_unavailable", "No stored access token; the Auth - Token Lifecycle workflow has not run.");
      }
      if (usable_until_epoch_ms <= Date.now()) {
        return refuse(output, "auth_unavailable", "Stored access token is past its usable_until instant; the Auth - Token Lifecycle workflow has not refreshed it.");
      }
    }

    // ----------------------------
    // Retry Policy
    // ----------------------------
    const max_attempts = parseInteger(input.max_attempts);
    const retry_delay_seconds = parseInteger(input.retry_delay_seconds);
    if (max_attempts === null || max_attempts < 1 || max_attempts > MAX_ATTEMPTS_LIMIT) {
      return refuse(output, "invalid_configuration", "Config http_max_attempts must be an integer between 1 and " + String(MAX_ATTEMPTS_LIMIT) + ".");
    }
    if (retry_delay_seconds === null || retry_delay_seconds < 1 || retry_delay_seconds > MAX_DELAY_SECONDS) {
      return refuse(output, "invalid_configuration", "Config http_retry_delay_seconds must be an integer between 1 and " + String(MAX_DELAY_SECONDS) + ".");
    }
    output.max_attempts = max_attempts;
    output.retry_delay_seconds = retry_delay_seconds;
    return output;
  } catch {
    return refuse(output, "invalid_request", "Unexpected failure while preparing the request.");
  }
};
