/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script stages an accepted email as a queue unit (upsert) and
 * decides the final 202 reply. It never overwrites a unit that is in
 * progress or already finalized.
 *
 * DESCRIPTION:
 * 0) No stored unit: create it as "staged" (is_new, index append needed).
 * 1) Stored unit still "staged": replace its payload with the newer event.
 * 2) Any other status (in_progress, done, failed_*, needs_review): leave
 *    the unit untouched; replay goes through the Replay Unit workflow.
 * 3) The reply code says which of these happened.
 *
 * EXTERNAL USAGE:
 * - input.existing_unit: Project storage value written by Intake,
 *   Queue - Supervisor and Queue - Replay Unit.
 *
 * EXPECTED INPUT:
 * - input.existing_unit: object, stored unit or {}.
 * - input.unit_id: string.
 * - input.email: object, normalized email.
 * - input.correlation_id: string.
 * - input.reply_body: object, accepted reply built by the previous step.
 *
 * OUTPUT:
 * - "should_write": boolean, store "unit".
 * - "is_new": boolean, append unit_id to the queue index.
 * - "unit": object, the unit to store.
 * - "http_status": number, always 202.
 * - "reply_body": object, same keys as every intake reply.
 * -----------------------------------------------------------
 */

const MAX_HISTORY = 20;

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

function appendHistory(history, entry) {
  const updated = Array.isArray(history) ? history.concat([entry]) : [entry];
  return updated.slice(Math.max(0, updated.length - MAX_HISTORY));
}

function buildNewUnit(unit_id, email, correlation_id, now_iso) {
  return {
    "unit_id": unit_id,
    "status": "staged",
    "payload": { "email": email },
    "correlation_id": correlation_id,
    "attempts": 0,
    "claim_id": "",
    "claimed_at": "",
    "result": {},
    "created_at": now_iso,
    "updated_at": now_iso,
    "history": [{ "at": now_iso, "event": "staged", "event_id": normalizeString(email.event_id) }],
  };
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const now_iso = new Date().toISOString();
  const unit_id = normalizeString(input.unit_id);
  const email = isPlainObject(input.email) ? input.email : {};
  const correlation_id = normalizeString(input.correlation_id);
  const reply_body = Object.assign({
    "status": "accepted", "code": "accepted", "message": "", "event_id": "", "correlation_id": correlation_id, "unit_id": unit_id, "errors": [],
  }, isPlainObject(input.reply_body) ? input.reply_body : {});

  const output = {
    "should_write": false,
    "is_new": false,
    "unit": {},
    "http_status": 202,
    "reply_body": reply_body,
  };

  const existing = isPlainObject(input.existing_unit) ? input.existing_unit : {};
  const existing_status = normalizeString(existing.status);

  if (normalizeString(existing.unit_id) === "") {
    output.should_write = true;
    output.is_new = true;
    output.unit = buildNewUnit(unit_id, email, correlation_id, now_iso);
    output.reply_body.code = "staged";
    output.reply_body.message = "Event staged for processing.";
    return output;
  }

  if (existing_status === "staged") {
    output.should_write = true;
    output.unit = Object.assign({}, existing, {
      "payload": { "email": email },
      "correlation_id": correlation_id,
      "updated_at": now_iso,
      "history": appendHistory(existing.history, { "at": now_iso, "event": "restaged", "event_id": normalizeString(email.event_id) }),
    });
    output.reply_body.code = "restaged";
    output.reply_body.message = "Event replaced the pending unit.";
    return output;
  }

  output.unit = existing;
  output.reply_body.code = existing_status === "in_progress" ? "already_in_progress" : "already_handled";
  output.reply_body.message = "Unit is " + (existing_status || "in an unknown state") + "; the event was not applied.";
  return output;
};
