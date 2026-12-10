/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script acquires the supervisor lease and freezes the list of units
 * this run will look at (an immutable snapshot of the queue index).
 *
 * DESCRIPTION:
 * 0) Validates the lease duration from Config Data.
 * 1) Refuses to run while another run holds an unexpired lease, so only
 *    one supervisor works the queue at a time.
 * 2) Deduplicates the index, keeping first-staged order.
 * 3) Returns the snapshot; units staged after this point wait for the next
 *    run. The loop iterates this array and never re-reads the index.
 *
 * EXTERNAL USAGE:
 * - input.index: Project storage list appended by the Intake workflow.
 * - input.lease: Project storage value written by this workflow.
 *
 * EXPECTED INPUT:
 * - input.index: array of unit IDs.
 * - input.lease: object { holder, acquired_at, expires_at_epoch_ms } or {}.
 * - input.lease_minutes: string or number, Config Data queue_lease_minutes.
 * - input.run_id: string, this execution's log URL.
 *
 * OUTPUT:
 * - "should_run": boolean.
 * - "snapshot": array of { unit_id } (never null).
 * - "lease": object, the lease to store when should_run.
 * - "released_lease": object, empty lease written at the end of the run.
 * - "message": string.
 * -----------------------------------------------------------
 */

const UNIT_ID_PATTERN = /^email-[A-Za-z0-9._:-]{1,128}$/;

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

exports.step = function (input) {
  const now_ms = Date.now();
  const output = {
    "should_run": false,
    "snapshot": [],
    "lease": {},
    "released_lease": { "holder": "", "acquired_at": "", "expires_at_epoch_ms": 0 },
    "message": "",
  };

  const lease_minutes = parseInteger(input.lease_minutes);
  if (lease_minutes === null || lease_minutes < 1 || lease_minutes > 240) {
    output.message = "Config queue_lease_minutes must be an integer between 1 and 240.";
    return output;
  }

  const run_id = normalizeString(input.run_id);
  if (run_id === "") {
    output.message = "Run identity is missing; refusing to take a lease.";
    return output;
  }

  const lease = isPlainObject(input.lease) ? input.lease : {};
  const lease_holder = normalizeString(lease.holder);
  const lease_expires = typeof lease.expires_at_epoch_ms === "number" ? lease.expires_at_epoch_ms : 0;
  if (lease_holder !== "" && lease_holder !== run_id && lease_expires > now_ms) {
    output.message = "Another supervisor run holds the lease until " + new Date(lease_expires).toISOString() + ".";
    return output;
  }

  const seen = new Set();
  const index = Array.isArray(input.index) ? input.index : [];
  for (const raw_unit_id of index) {
    const unit_id = normalizeString(raw_unit_id);
    if (!UNIT_ID_PATTERN.test(unit_id) || seen.has(unit_id)) continue;
    seen.add(unit_id);
    output.snapshot.push({ "unit_id": unit_id });
  }

  output.should_run = true;
  output.lease = {
    "holder": run_id,
    "acquired_at": new Date(now_ms).toISOString(),
    "expires_at_epoch_ms": now_ms + lease_minutes * 60000,
  };
  output.message = "Snapshot of " + String(output.snapshot.length) + " unit(s) taken.";
  return output;
};
