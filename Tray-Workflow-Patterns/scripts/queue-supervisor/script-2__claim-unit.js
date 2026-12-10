/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script claims one queue unit for this supervisor run. Only a
 * "staged" unit can be claimed; the claim is the unit's status/claim
 * column (status, claim_id, claimed_at).
 *
 * DESCRIPTION:
 * 0) Skips missing units and any status other than "staged".
 * 1) Sets status "in_progress", claim_id = this run, claimed_at = now,
 *    and increments attempts.
 *
 * EXTERNAL USAGE:
 * - input.unit: Project storage value written by Intake, this workflow
 *   and Queue - Replay Unit.
 *
 * EXPECTED INPUT:
 * - input.unit: object or {}.
 * - input.expected_unit_id: string, ID from the snapshot.
 * - input.run_id: string.
 *
 * OUTPUT:
 * - "should_process": boolean.
 * - "skip_reason": string.
 * - "claimed_unit": object, unit to store (empty when skipped).
 * - "worker_input": object, payload for the worker (empty when skipped).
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

exports.step = function (input) {
  const unit = isPlainObject(input.unit) ? input.unit : {};
  const expected_unit_id = normalizeString(input.expected_unit_id);
  const run_id = normalizeString(input.run_id);
  const output = { "should_process": false, "skip_reason": "", "claimed_unit": {}, "worker_input": {} };

  if (normalizeString(unit.unit_id) !== expected_unit_id || expected_unit_id === "") {
    output.skip_reason = "unit_not_found";
    return output;
  }
  if (normalizeString(unit.status) !== "staged") {
    output.skip_reason = "status_" + (normalizeString(unit.status) || "unknown");
    return output;
  }
  if (run_id === "") {
    output.skip_reason = "missing_run_id";
    return output;
  }

  const now_iso = new Date().toISOString();
  const history = (Array.isArray(unit.history) ? unit.history : []).concat([{ "at": now_iso, "event": "claimed", "claim_id": run_id }]);
  output.should_process = true;
  output.claimed_unit = Object.assign({}, unit, {
    "status": "in_progress",
    "claim_id": run_id,
    "claimed_at": now_iso,
    "attempts": (Number.isInteger(unit.attempts) ? unit.attempts : 0) + 1,
    "updated_at": now_iso,
    "history": history.slice(Math.max(0, history.length - MAX_HISTORY)),
  });
  output.worker_input = {
    "unit_id": expected_unit_id,
    "claim_id": run_id,
    "correlation_id": normalizeString(unit.correlation_id) || expected_unit_id,
    "email": isPlainObject(unit.payload) && isPlainObject(unit.payload.email) ? unit.payload.email : {},
  };
  return output;
};
