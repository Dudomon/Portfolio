/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script finalizes one claimed unit from the worker's result. It is
 * idempotent: it writes only while this run still owns the claim, and
 * running it again on an already finalized unit changes nothing.
 *
 * DESCRIPTION:
 * 0) Trusts the worker response only when it echoes this unit_id and
 *    claim_id (a missing or stale response is treated as unknown).
 * 1) Maps the worker status to the unit status:
 *      done             order_created, already_exists, confirmed_created
 *      failed_retryable confirmed_absent, lookup_failed, provider_failed,
 *                       and systemic failures (auth, environment, model)
 *      failed_permanent invalid_data, order_rejected
 *      needs_review     still_unknown, conflict, unknown worker outcome
 * 2) Stop-the-batch rule: needs_review and systemic failures stop the run;
 *    the remaining snapshot units stay "staged" for the next run.
 *
 * EXTERNAL USAGE:
 * - input.worker_response: result of the extraction worker.
 * - input.fresh_unit: Project storage value re-read after the worker ran.
 *
 * EXPECTED INPUT:
 * - input.fresh_unit: object.
 * - input.worker_response: object or {}.
 * - input.expected_unit_id: string.
 * - input.run_id: string.
 *
 * OUTPUT:
 * - "should_write": boolean.
 * - "finalized_unit": object.
 * - "unit_status": string.
 * - "stop_batch": boolean.
 * - "message": string.
 * -----------------------------------------------------------
 */

const MAX_HISTORY = 20;
const STATUS_MAP = {
  "order_created": "done",
  "already_exists": "done",
  "confirmed_created": "done",
  "confirmed_absent": "failed_retryable",
  "lookup_failed": "failed_retryable",
  "provider_failed": "failed_retryable",
  "model_retired": "failed_retryable",
  "auth_unavailable": "failed_retryable",
  "environment_mismatch": "failed_retryable",
  "technical_failure": "failed_retryable",
  "invalid_data": "failed_permanent",
  "order_rejected": "failed_permanent",
  "still_unknown": "needs_review",
  "conflict": "needs_review",
};
const SYSTEMIC_STATUSES = ["model_retired", "auth_unavailable", "environment_mismatch", "technical_failure", "provider_failed", "lookup_failed"];

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalizeString(value) {
  if (typeof value !== "string") return "";
  return value.trim();
}

exports.step = function (input) {
  const fresh_unit = isPlainObject(input.fresh_unit) ? input.fresh_unit : {};
  const worker_response = isPlainObject(input.worker_response) ? input.worker_response : {};
  const expected_unit_id = normalizeString(input.expected_unit_id);
  const run_id = normalizeString(input.run_id);
  const output = { "should_write": false, "finalized_unit": fresh_unit, "unit_status": normalizeString(fresh_unit.status), "stop_batch": false, "message": "" };

  // ----------------------------
  // Claim Ownership (idempotency)
  // ----------------------------
  if (normalizeString(fresh_unit.unit_id) !== expected_unit_id || normalizeString(fresh_unit.claim_id) !== run_id) {
    output.message = "Claim no longer owned by this run; nothing written.";
    return output;
  }
  if (normalizeString(fresh_unit.status) !== "in_progress") {
    output.message = "Unit already finalized as " + normalizeString(fresh_unit.status) + "; nothing written.";
    return output;
  }

  // ----------------------------
  // Worker Outcome
  // ----------------------------
  const echoes_claim = normalizeString(worker_response.unit_id) === expected_unit_id
    && normalizeString(worker_response.claim_id) === run_id;
  const worker_status = echoes_claim ? normalizeString(worker_response.status) : "";
  const unit_status = STATUS_MAP[worker_status] || "needs_review";

  output.stop_batch = unit_status === "needs_review" || SYSTEMIC_STATUSES.includes(worker_status);
  output.unit_status = unit_status;
  output.should_write = true;

  const now_iso = new Date().toISOString();
  const history = (Array.isArray(fresh_unit.history) ? fresh_unit.history : []).concat([{
    "at": now_iso, "event": "finalized", "claim_id": run_id, "worker_status": worker_status || "unknown",
  }]);
  output.finalized_unit = Object.assign({}, fresh_unit, {
    "status": unit_status,
    "updated_at": now_iso,
    "result": {
      "worker_status": worker_status || "unknown",
      "order_id": echoes_claim ? normalizeString(worker_response.order_id) : "",
      "do_not_replay": unit_status === "needs_review" || worker_response.do_not_replay === true,
      "message": echoes_claim ? normalizeString(worker_response.message) : "Worker returned no result for this claim; the outcome is unknown.",
      "finalized_by": run_id,
    },
    "history": history.slice(Math.max(0, history.length - MAX_HISTORY)),
  });
  output.message = "Unit " + expected_unit_id + " finalized as " + unit_status + (output.stop_batch ? "; stopping the batch." : ".");
  return output;
};
