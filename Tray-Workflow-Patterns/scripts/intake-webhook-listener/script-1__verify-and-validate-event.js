/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script authenticates an inbound Acme Supply event with a shared
 * secret header, validates the payload shape, and decides the HTTP reply
 * (202 / 400 / 401 / 503) and the downstream route.
 *
 * DESCRIPTION:
 * 0) Fails closed when the expected secret is not configured (503).
 * 1) Compares the x-acme-intake-secret header in constant time (401).
 * 2) Validates the envelope and the per-event-type data (400).
 * 3) Builds the accepted reply (202), the normalized email and queue unit
 *    ID for email.received, and the alert entry for email.bounced. For
 *    email.received the staging step may refine the 202 reply.
 *
 * EXTERNAL USAGE:
 * - input.headers / input.body: the sender's request; they decide the reply
 *   status and whether any downstream workflow is called.
 *
 * EXPECTED INPUT:
 * - input.headers: object, webhook request headers.
 * - input.body: object, webhook request body.
 * - input.expected_secret: string, Config Data intake_shared_secret.
 *
 * OUTPUT:
 * - "http_status": number, 202 | 400 | 401 | 503.
 * - "reply_body": object, stable keys: status, code, message, event_id,
 *   correlation_id, errors.
 * - "route": string, "email.received" | "email.bounced" | "none".
 * - "correlation_id": string.
 * - "unit_id": string, queue unit identity ("email-" + message_id).
 * - "email": object, normalized email (empty values unless routed).
 * - "bounce_alert": object, error contract (empty values unless routed).
 * -----------------------------------------------------------
 */

const SECRET_HEADER = "x-acme-intake-secret";
const CORRELATION_HEADER = "x-correlation-id";
const SUPPORTED_EVENT_TYPES = ["email.received", "email.bounced"];
const IDENTIFIER_PATTERN = /^[A-Za-z0-9._:-]{1,128}$/;
const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const MAX_BODY_TEXT_LENGTH = 20000;
// Demo-only fault controls, forwarded to the mock provider. Unknown values
// fall back to the first (no fault) entry.
const TEST_CONTROLS = {
  "llm_behavior": ["faithful", "needs_repair", "always_invalid"],
  "llm_fault": ["none", "server_error_once", "delay", "malformed"],
  "reference_fault": ["none", "server_error_once"],
  "create_fault": ["none", "rate_limited_once", "server_error", "delay", "lost_response", "malformed", "reject"],
  "reconcile_lookup_fault": ["none", "server_error"],
};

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

function lowerCaseHeaders(raw_headers) {
  const headers = {};
  if (!isPlainObject(raw_headers)) return headers;
  for (const header_name of Object.keys(raw_headers)) {
    headers[header_name.toLowerCase()] = raw_headers[header_name];
  }
  return headers;
}

// Compares every character even after a mismatch so the comparison time
// does not reveal how much of the secret was right.
function secretsMatch(provided, expected) {
  const max_length = Math.max(provided.length, expected.length);
  let difference = provided.length === expected.length ? 0 : 1;
  for (let index = 0; index < max_length; index += 1) {
    const provided_code = index < provided.length ? provided.charCodeAt(index) : 0;
    const expected_code = index < expected.length ? expected.charCodeAt(index) : 0;
    difference |= provided_code ^ expected_code;
  }
  return difference === 0;
}

function isIsoTimestamp(value) {
  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/.test(value)) return false;
  return !Number.isNaN(Date.parse(value));
}

function normalizeControls(raw_controls) {
  const controls = isPlainObject(raw_controls) ? raw_controls : {};
  const normalized = {};
  for (const control_name of Object.keys(TEST_CONTROLS)) {
    const allowed_values = TEST_CONTROLS[control_name];
    const requested = normalizeString(controls[control_name]);
    normalized[control_name] = allowed_values.includes(requested) ? requested : allowed_values[0];
  }
  return normalized;
}

function emptyEmail() {
  return {
    "event_id": "",
    "message_id": "",
    "from": "",
    "subject": "",
    "body_text": "",
    "received_at": "",
    "sender_domain": "",
    "test_controls": normalizeControls({}),
  };
}

function emptyAlert() {
  return {
    "source_workflow": "[DEMO] Intake - Webhook Listener",
    "stage": "",
    "error_type": "",
    "service": "",
    "operation": "",
    "status_code": 0,
    "provider_message": "",
    "summary": "",
    "business_reference": "",
    "correlation_id": "",
    "severity": "warning",
    "do_not_replay": false,
    "details": {},
  };
}

function buildOutput() {
  return {
    "http_status": 503,
    "reply_body": {
      "status": "rejected",
      "code": "intake_misconfigured",
      "message": "",
      "event_id": "",
      "correlation_id": "",
      "unit_id": "",
      "errors": [],
    },
    "route": "none",
    "correlation_id": "",
    "unit_id": "",
    "email": emptyEmail(),
    "bounce_alert": emptyAlert(),
  };
}

function reject(output, http_status, code, message, errors) {
  output.http_status = http_status;
  output.reply_body.status = "rejected";
  output.reply_body.code = code;
  output.reply_body.message = message;
  output.reply_body.errors = errors;
  output.route = "none";
  return output;
}

// ----------------------------
// END: Helpers
// ----------------------------

// ----------------------------
// Payload Validation
// Returns a list of { field, issue }; empty means valid.
// ----------------------------

function validateEnvelope(body) {
  const errors = [];
  if (!IDENTIFIER_PATTERN.test(normalizeString(body.event_id))) {
    errors.push({ "field": "event_id", "issue": "must be 1-128 characters of letters, digits, '.', '_', ':' or '-'" });
  }
  if (!SUPPORTED_EVENT_TYPES.includes(normalizeString(body.event_type))) {
    errors.push({ "field": "event_type", "issue": "must be one of " + SUPPORTED_EVENT_TYPES.join(", ") });
  }
  if (!isIsoTimestamp(normalizeString(body.occurred_at))) {
    errors.push({ "field": "occurred_at", "issue": "must be an ISO 8601 timestamp with a time zone" });
  }
  if (!isPlainObject(body.data)) {
    errors.push({ "field": "data", "issue": "must be an object" });
  }
  return errors;
}

function validateEmailReceived(data) {
  const errors = [];
  if (!IDENTIFIER_PATTERN.test(normalizeString(data.message_id))) {
    errors.push({ "field": "data.message_id", "issue": "is required (1-128 safe characters)" });
  }
  if (!EMAIL_PATTERN.test(normalizeString(data.from))) {
    errors.push({ "field": "data.from", "issue": "must be an email address" });
  }
  if (typeof data.subject !== "string") {
    errors.push({ "field": "data.subject", "issue": "must be a string" });
  }
  const body_text = normalizeString(data.body_text);
  if (body_text === "") {
    errors.push({ "field": "data.body_text", "issue": "must be a non-empty string" });
  } else if (body_text.length > MAX_BODY_TEXT_LENGTH) {
    errors.push({ "field": "data.body_text", "issue": "must be at most " + String(MAX_BODY_TEXT_LENGTH) + " characters" });
  }
  return errors;
}

function validateEmailBounced(data) {
  const errors = [];
  if (!IDENTIFIER_PATTERN.test(normalizeString(data.message_id))) {
    errors.push({ "field": "data.message_id", "issue": "is required (1-128 safe characters)" });
  }
  if (normalizeString(data.reason) === "") {
    errors.push({ "field": "data.reason", "issue": "must be a non-empty string" });
  }
  return errors;
}

// ----------------------------
// END: Payload Validation
// ----------------------------

exports.step = function (input) {
  const output = buildOutput();

  try {
    // ----------------------------
    // Configuration
    // ----------------------------
    const expected_secret = normalizeString(input.expected_secret);
    if (expected_secret === "") {
      return reject(output, 503, "intake_misconfigured", "Intake is not configured to accept events.", []);
    }

    // ----------------------------
    // Shared-Secret Check
    // ----------------------------
    const headers = lowerCaseHeaders(input.headers);
    const provided_secret = normalizeString(headers[SECRET_HEADER]);
    if (provided_secret === "" || !secretsMatch(provided_secret, expected_secret)) {
      return reject(output, 401, "unauthorized", "Missing or invalid " + SECRET_HEADER + " header.", []);
    }

    // ----------------------------
    // Payload Validation
    // ----------------------------
    const body = isPlainObject(input.body) ? input.body : {};
    let errors = validateEnvelope(body);
    const event_type = normalizeString(body.event_type);
    const data = isPlainObject(body.data) ? body.data : {};
    if (errors.length === 0 && event_type === "email.received") errors = validateEmailReceived(data);
    if (errors.length === 0 && event_type === "email.bounced") errors = validateEmailBounced(data);

    const event_id = normalizeString(body.event_id);
    output.reply_body.event_id = IDENTIFIER_PATTERN.test(event_id) ? event_id : "";

    if (errors.length > 0) {
      return reject(output, 400, "invalid_payload", "Payload failed validation.", errors);
    }

    // ----------------------------
    // Accepted Event
    // The correlation ID is the sender's header when it is well formed,
    // otherwise it is derived from the event ID (same event, same trace).
    // ----------------------------
    const header_correlation = normalizeString(headers[CORRELATION_HEADER]);
    const correlation_id = IDENTIFIER_PATTERN.test(header_correlation) ? header_correlation : "intake-" + event_id;

    output.http_status = 202;
    output.route = event_type;
    output.correlation_id = correlation_id;
    output.reply_body = {
      "status": "accepted",
      "code": "accepted",
      "message": "Event accepted for processing.",
      "event_id": event_id,
      "correlation_id": correlation_id,
      "unit_id": "",
      "errors": [],
    };

    if (event_type === "email.received") {
      const from_address = normalizeString(data.from).toLowerCase();
      output.unit_id = "email-" + normalizeString(data.message_id);
      output.reply_body.unit_id = output.unit_id;
      output.email = {
        "event_id": event_id,
        "message_id": normalizeString(data.message_id),
        "from": from_address,
        "subject": normalizeString(data.subject),
        "body_text": normalizeString(data.body_text),
        "received_at": normalizeString(body.occurred_at),
        "sender_domain": from_address.slice(from_address.indexOf("@") + 1),
        "test_controls": normalizeControls(data.test_controls),
      };
    }

    if (event_type === "email.bounced") {
      output.bounce_alert = {
        "source_workflow": "[DEMO] Intake - Webhook Listener",
        "stage": "email_bounce",
        "error_type": "delivery_failure",
        "service": "Acme outbound email",
        "operation": "email delivery",
        "status_code": 0,
        "provider_message": normalizeString(data.reason),
        "summary": "Outbound email bounced.",
        "business_reference": normalizeString(data.message_id),
        "correlation_id": correlation_id,
        "severity": "warning",
        "do_not_replay": false,
        "details": {},
      };
    }

    return output;
  } catch {
    return reject(output, 503, "intake_failure", "Intake could not process the event.", []);
  }
};
