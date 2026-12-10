/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script tells the caller where the error record was written: the
 * primary Project log, or the Account-scoped fallback log when the primary
 * write failed.
 *
 * DESCRIPTION:
 * 0) Reads the primary write's error (null when the write succeeded).
 * 1) Returns { recorded, sink, record_id, message }.
 *
 * EXTERNAL USAGE:
 * - None.
 *
 * EXPECTED INPUT:
 * - input.record: object, the record built by this workflow.
 * - input.primary_error: object or null, the primary storage step error.
 *
 * OUTPUT:
 * - "response": object { recorded, sink, record_id, message }.
 * -----------------------------------------------------------
 */

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

exports.step = function (input) {
  const record = isPlainObject(input.record) ? input.record : {};
  const primary_failed = isPlainObject(input.primary_error) && Object.keys(input.primary_error).length > 0;
  return {
    "response": {
      "recorded": true,
      "sink": primary_failed ? "fallback" : "primary",
      "record_id": typeof record.record_id === "string" ? record.record_id : "",
      "message": typeof record.message === "string" ? record.message : "",
    },
  };
};
