/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script turns the login response contract from the shared HTTP hop
 * into a storable token record with an absolute expiry and an earlier
 * "usable until" instant, or into an alert when no usable token exists.
 *
 * DESCRIPTION:
 * 0) Validates the refresh safety margin from Config Data.
 * 1) Reads the hop contract; an HTTP failure was already recorded by the
 *    hop (failure_reported) and is not recorded again here.
 * 2) Validates access_token and expires_in.
 * 3) Computes obtained_at, expires_at and usable_until (expiry - margin).
 *
 * EXTERNAL USAGE:
 * - input.login_contract: shared HTTP hop contract for auth.login; its body
 *   carries the token lifetime.
 *
 * EXPECTED INPUT:
 * - input.login_contract: object { ok, status_code, body, failure_reported }.
 * - input.margin_seconds: string or number, refresh safety margin.
 *
 * OUTPUT:
 * - "valid": boolean, a usable token record was built.
 * - "technical_failure": boolean.
 * - "should_continue": boolean, safe to write the token record.
 * - "message": string.
 * - "token_record": object, always the same keys (empty values on failure).
 * - "needs_alert": boolean, a failure not yet recorded by the hop.
 * - "alert_entry": object, error contract for the Ops reporter.
 * - "meta": object, safe trace context (never the token value).
 * -----------------------------------------------------------
 */

const MIN_MARGIN_SECONDS = 0;
const MAX_MARGIN_SECONDS = 3600;

// ----------------------------
// Helpers
// ----------------------------

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function parseInteger(value) {
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string" && /^\d+$/.test(value.trim())) return Number(value.trim());
  return null;
}

function emptyTokenRecord() {
  return {
    "access_token": "",
    "token_type": "",
    "obtained_at": "",
    "expires_at": "",
    "usable_until": "",
    "usable_until_epoch_ms": 0,
  };
}

function buildAlertEntry(summary, status_code) {
  return {
    "source_workflow": "[DEMO] Auth - Token Lifecycle",
    "stage": "token_refresh",
    "error_type": summary === "" ? "" : "technical_failure",
    "service": "Token lifecycle",
    "operation": "auth.login",
    "status_code": status_code,
    "provider_message": "",
    "summary": summary,
    "business_reference": "mock-provider-token",
    "correlation_id": "",
    "severity": "error",
    "do_not_replay": false,
    "details": {},
  };
}

function buildOutput() {
  return {
    "valid": true,
    "technical_failure": false,
    "should_continue": true,
    "message": "",
    "token_record": emptyTokenRecord(),
    "needs_alert": false,
    "alert_entry": buildAlertEntry("", 0),
    "meta": {},
  };
}

function fail(output, message, already_reported, status_code) {
  output.valid = false;
  output.technical_failure = true;
  output.should_continue = false;
  output.message = message;
  output.token_record = emptyTokenRecord();
  output.needs_alert = !already_reported;
  output.alert_entry = buildAlertEntry(message, status_code);
  return output;
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const output = buildOutput();

  try {
    // ----------------------------
    // Configuration
    // ----------------------------
    const margin_seconds = parseInteger(input.margin_seconds);
    if (margin_seconds === null || margin_seconds < MIN_MARGIN_SECONDS || margin_seconds > MAX_MARGIN_SECONDS) {
      return fail(output, "Config token_refresh_margin_seconds must be an integer between 0 and 3600.", false, 0);
    }

    // ----------------------------
    // Hop Contract
    // ----------------------------
    const contract = isPlainObject(input.login_contract) ? input.login_contract : {};
    const status_code = typeof contract.status_code === "number" ? contract.status_code : 0;
    output.meta = { "status_code": status_code, "classification": typeof contract.classification === "string" ? contract.classification : "" };
    if (contract.ok !== true) {
      return fail(output, "Mock provider login did not succeed (" + (output.meta.classification || "no contract") + ").", contract.failure_reported === true, status_code);
    }

    const body = isPlainObject(contract.body) ? contract.body : {};
    const access_token = typeof body.access_token === "string" ? body.access_token.trim() : "";
    const expires_in = parseInteger(body.expires_in);
    if (access_token === "") {
      return fail(output, "Mock provider login response has no access_token.", false, status_code);
    }
    if (expires_in === null || expires_in <= 0) {
      return fail(output, "Mock provider login response has no positive expires_in.", false, status_code);
    }
    if (margin_seconds >= expires_in) {
      return fail(output, "Refresh margin is not shorter than the token lifetime; the token would never be usable.", false, status_code);
    }

    // ----------------------------
    // Expiry Math
    // Absolute instants are stored so readers never need the login time.
    // ----------------------------
    const obtained_epoch_ms = Date.now();
    const expires_epoch_ms = obtained_epoch_ms + expires_in * 1000;
    const usable_until_epoch_ms = expires_epoch_ms - margin_seconds * 1000;

    output.token_record = {
      "access_token": access_token,
      "token_type": typeof body.token_type === "string" && body.token_type !== "" ? body.token_type : "Bearer",
      "obtained_at": new Date(obtained_epoch_ms).toISOString(),
      "expires_at": new Date(expires_epoch_ms).toISOString(),
      "usable_until": new Date(usable_until_epoch_ms).toISOString(),
      "usable_until_epoch_ms": usable_until_epoch_ms,
    };
    output.message = "Token refreshed.";
    output.meta = {
      "status_code": status_code,
      "classification": "success",
      "expires_in_seconds": expires_in,
      "margin_seconds": margin_seconds,
      "usable_until": output.token_record.usable_until,
    };
    return output;
  } catch {
    return fail(output, "Unexpected failure while computing the token expiry.", false, 0);
  }
};
