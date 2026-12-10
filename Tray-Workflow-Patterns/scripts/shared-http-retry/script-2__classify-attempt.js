/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script classifies one HTTP attempt (a received response or a
 * transport failure) and decides whether the retry loop stops.
 * The same body runs in two steps: after a received response (success
 * path of the HTTP step) and after a transport failure (error path).
 *
 * DESCRIPTION:
 * 0) Derives the attempt number from the loop index (0-based).
 * 1) Classifies: success, rate_limited, server_error, unauthorized,
 *    rejected, environment_mismatch, malformed_response, timeout,
 *    connection_refused, transport_error.
 * 2) Retry rule: 429 and refused connections are always retryable (the
 *    provider did not act). Timeouts and 5xx are retryable only for
 *    idempotent requests; for a write they are "uncertain" and never
 *    retried here, because the write may have happened.
 * 3) Stops when the result is final or the attempt budget is used.
 *
 * EXTERNAL USAGE:
 * - input.response / input.transport_error: what the provider returned or
 *   how the connection failed; they decide classification and retry.
 *
 * EXPECTED INPUT:
 * - input.response: object { status_code, body } or {} on transport error.
 * - input.transport_error: object (Tray step error) or {} when received.
 * - input.loop_index: number, 0-based loop index.
 * - input.max_attempts: number.
 * - input.idempotent: boolean.
 * - input.expected_environment: string.
 *
 * OUTPUT:
 * - "attempt": number, 1-based.
 * - "kind": string, "received" | "transport".
 * - "ok": boolean.
 * - "status_code": number, 0 when nothing was received.
 * - "body": object or string, normalized response body.
 * - "classification": string.
 * - "retryable": boolean, the class allows a retry.
 * - "uncertain": boolean, a write may or may not have happened.
 * - "should_break": boolean, stop the retry loop.
 * - "provider_message": string, the provider's own error message.
 * -----------------------------------------------------------
 */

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

function normalizeBody(raw_body) {
  if (isPlainObject(raw_body)) return raw_body;
  if (typeof raw_body === "string") {
    const trimmed = raw_body.trim();
    if (trimmed.startsWith("{")) {
      try {
        const parsed = JSON.parse(trimmed);
        if (isPlainObject(parsed)) return parsed;
      } catch {
        return trimmed;
      }
    }
    return trimmed;
  }
  return "";
}

function providerMessage(body) {
  if (isPlainObject(body) && isPlainObject(body.error)) return normalizeString(body.error.message);
  return "";
}

function classifyReceived(status_code, body, idempotent, expected_environment) {
  const is_object = isPlainObject(body);
  if (status_code >= 200 && status_code < 300) {
    if (!is_object) {
      return { "classification": "malformed_response", "ok": false, "retryable": false, "uncertain": !idempotent };
    }
    if (normalizeString(body.environment) !== expected_environment) {
      return { "classification": "environment_mismatch", "ok": false, "retryable": false, "uncertain": !idempotent };
    }
    return { "classification": "success", "ok": true, "retryable": false, "uncertain": false };
  }
  if (status_code === 429) {
    return { "classification": "rate_limited", "ok": false, "retryable": true, "uncertain": false };
  }
  if (status_code >= 500) {
    return { "classification": "server_error", "ok": false, "retryable": idempotent, "uncertain": !idempotent };
  }
  if (status_code === 409 && is_object && isPlainObject(body.error) && body.error.code === "environment_mismatch") {
    return { "classification": "environment_mismatch", "ok": false, "retryable": false, "uncertain": false };
  }
  if (status_code === 401 || status_code === 403) {
    return { "classification": "unauthorized", "ok": false, "retryable": false, "uncertain": false };
  }
  return { "classification": "rejected", "ok": false, "retryable": false, "uncertain": false };
}

function classifyTransport(transport_error, idempotent) {
  const error_text = JSON.stringify(transport_error || {}).toLowerCase();
  if (/timed out|timeout|etimedout|esockettimedout/.test(error_text)) {
    return { "classification": "timeout", "ok": false, "retryable": idempotent, "uncertain": !idempotent };
  }
  if (/econnrefused|connection refused/.test(error_text)) {
    return { "classification": "connection_refused", "ok": false, "retryable": true, "uncertain": false };
  }
  // DNS, TLS and unknown failures: not retried; a write stays uncertain.
  return { "classification": "transport_error", "ok": false, "retryable": false, "uncertain": !idempotent };
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const loop_index = typeof input.loop_index === "number" ? input.loop_index : 0;
  const max_attempts = Number.isInteger(input.max_attempts) && input.max_attempts > 0 ? input.max_attempts : 1;
  const idempotent = input.idempotent === true;
  const response = isPlainObject(input.response) ? input.response : {};
  const is_received = typeof response.status_code === "number";

  const output = {
    "attempt": loop_index + 1,
    "kind": is_received ? "received" : "transport",
    "ok": false,
    "status_code": is_received ? response.status_code : 0,
    "body": "",
    "classification": "transport_error",
    "retryable": false,
    "uncertain": !idempotent,
    "should_break": true,
    "provider_message": "",
  };

  try {
    let verdict;
    if (is_received) {
      output.body = normalizeBody(response.body);
      output.provider_message = providerMessage(output.body);
      verdict = classifyReceived(response.status_code, output.body, idempotent, normalizeString(input.expected_environment));
    } else {
      verdict = classifyTransport(input.transport_error, idempotent);
      output.provider_message = isPlainObject(input.transport_error) ? normalizeString(input.transport_error.message).slice(0, 300) : "";
    }

    output.ok = verdict.ok;
    output.classification = verdict.classification;
    output.retryable = verdict.retryable;
    output.uncertain = verdict.uncertain;
    output.should_break = !verdict.retryable || output.attempt >= max_attempts;
    return output;
  } catch {
    output.should_break = true;
    return output;
  }
};
