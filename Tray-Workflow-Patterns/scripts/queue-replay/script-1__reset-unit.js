/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script decides whether one queue unit may be replayed and, if so,
 * resets it to "staged" for the next supervisor run.
 *
 * DESCRIPTION:
 * 0) Replay is safe by construction: the worker always looks the order up
 *    by its stable external reference before creating it, so re-running a
 *    unit whose order exists finds it instead of creating a duplicate.
 * 1) Allowed: failed_retryable, failed_permanent, and in_progress whose
 *    claim is older than queue_claim_stale_minutes (a crashed run).
 * 2) needs_review (outcome unknown) requires operator_confirmed_checked,
 *    i.e. a person has checked the destination.
 * 3) Refused: done, staged, a fresh in_progress claim, unknown units.
 *
 * EXTERNAL USAGE:
 * - input.unit: Project storage value written by Intake, Queue -
 *   Supervisor and this workflow.
 *
 * EXPECTED INPUT:
 * - input.unit: object or {}.
 * - input.unit_id: string, requested unit (from the protected webhook).
 * - input.operator_confirmed_checked: boolean.
 * - input.reason: string, operator note kept in the unit history.
 * - input.stale_minutes: string or number, Config Data
 *   queue_claim_stale_minutes.
 *
 * OUTPUT:
 * - "should_write": boolean.
 * - "http_status": number, 200 when replayed, 409 when refused.
 * - "unit": object, the reset unit (or the unchanged one).
 * - "response": object { replayed, unit_id, previous_status, message }.
 * -----------------------------------------------------------
 */

const MAX_HISTORY = 20;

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

function refuse(output, message) {
  output.response.message = message;
  return output;
}

exports.step = function (input) {
  const unit = isPlainObject(input.unit) ? input.unit : {};
  const unit_id = normalizeString(input.unit_id);
  const previous_status = normalizeString(unit.status);
  const output = {
    "should_write": false,
    "http_status": 409,
    "unit": unit,
    "response": { "replayed": false, "unit_id": unit_id, "previous_status": previous_status, "message": "" },
  };

  if (unit_id === "" || normalizeString(unit.unit_id) !== unit_id) return refuse(output, "Unit not found.");

  const stale_minutes = parseInteger(input.stale_minutes);
  if (stale_minutes === null || stale_minutes < 1) return refuse(output, "Config queue_claim_stale_minutes must be a positive integer.");

  if (previous_status === "done") return refuse(output, "Unit is done; replay refused.");
  if (previous_status === "staged") return refuse(output, "Unit is already staged.");
  if (previous_status === "in_progress") {
    const claimed_ms = Date.parse(normalizeString(unit.claimed_at));
    const is_stale = !Number.isNaN(claimed_ms) && Date.now() - claimed_ms > stale_minutes * 60000;
    if (!is_stale) return refuse(output, "Unit is being processed by a live claim; replay refused.");
  } else if (previous_status === "needs_review") {
    if (input.operator_confirmed_checked !== true) {
      return refuse(output, "Outcome was unknown; check the destination and replay with operator_confirmed_checked = true.");
    }
  } else if (!["failed_retryable", "failed_permanent"].includes(previous_status)) {
    return refuse(output, "Status " + (previous_status || "unknown") + " cannot be replayed.");
  }

  const now_iso = new Date().toISOString();
  const history = (Array.isArray(unit.history) ? unit.history : []).concat([{
    "at": now_iso, "event": "replay_requested", "previous_status": previous_status, "reason": normalizeString(input.reason).slice(0, 200),
  }]);
  output.should_write = true;
  output.http_status = 200;
  output.unit = Object.assign({}, unit, {
    "status": "staged",
    "claim_id": "",
    "claimed_at": "",
    "updated_at": now_iso,
    "history": history.slice(Math.max(0, history.length - MAX_HISTORY)),
  });
  output.response.replayed = true;
  output.response.message = "Unit reset from " + previous_status + " to staged; the next supervisor run will process it.";
  return output;
};
