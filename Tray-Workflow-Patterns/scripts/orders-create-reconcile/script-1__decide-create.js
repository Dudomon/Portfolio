/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script is the find-before-create gate: from a read-only lookup by
 * external reference it decides whether the order already exists, whether
 * the destination is in a conflicting state, or whether it is safe to
 * create, and it builds the create request.
 *
 * DESCRIPTION:
 * 0) Lookup failed: do not create (the hop already recorded the failure).
 * 1) Exactly one match with exactly the same fields: already_exists.
 * 2) A match with different fields, or several matches: conflict. Stop,
 *    alert, do not replay before a person checks the destination.
 * 3) No match: create.
 *
 * EXTERNAL USAGE:
 * - input.lookup_contract: shared hop contract for orders.lookup; its body
 *   lists the destination orders with this external reference.
 *
 * EXPECTED INPUT:
 * - input.lookup_contract: object { ok, body { found, orders } }.
 * - input.order: object, the enriched order.
 * - input.external_reference: string, stable per queue unit.
 * - input.create_fault: string, demo fault control.
 * - input.correlation_id: string.
 *
 * OUTPUT:
 * - "should_create": boolean.
 * - "decision": string, "create" | "already_exists" | "conflict" |
 *   "lookup_failed" | "invalid_request".
 * - "existing_order_id": string.
 * - "create_request": object, orders.create body (empty unless create).
 * - "needs_alert": boolean.
 * - "alert_entry": object, error contract for the Ops reporter.
 * -----------------------------------------------------------
 */

const COMPARED_FIELDS = ["po_number", "supplier_name", "currency", "requested_delivery_date", "ship_to_code", "order_total"];
const COMPARED_LINE_FIELDS = ["sku", "quantity", "unit_code", "unit_price"];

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

// Exact comparison: same fields, same types, same line order. No trimming,
// rounding or case folding: a near match is a different order.
function comparableOrder(order) {
  const source = isPlainObject(order) ? order : {};
  const comparable = {};
  for (const field_name of COMPARED_FIELDS) comparable[field_name] = source[field_name] === undefined ? null : source[field_name];
  comparable.lines = (Array.isArray(source.lines) ? source.lines : []).map(function (line) {
    const comparable_line = {};
    for (const field_name of COMPARED_LINE_FIELDS) comparable_line[field_name] = isPlainObject(line) && line[field_name] !== undefined ? line[field_name] : null;
    return comparable_line;
  });
  return JSON.stringify(comparable);
}

function buildAlertEntry(summary, external_reference, correlation_id) {
  return {
    "source_workflow": "[DEMO] Orders - Create With Reconciliation",
    "stage": "find_before_create",
    "error_type": summary === "" ? "" : "destination_conflict",
    "service": "Acme order API",
    "operation": "orders.lookup",
    "status_code": 0,
    "provider_message": "",
    "summary": summary,
    "business_reference": external_reference,
    "correlation_id": correlation_id,
    "severity": "error",
    "do_not_replay": summary !== "",
    "details": {},
  };
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const external_reference = normalizeString(input.external_reference);
  const correlation_id = normalizeString(input.correlation_id);
  const order = isPlainObject(input.order) ? input.order : {};
  const output = {
    "should_create": false,
    "decision": "lookup_failed",
    "existing_order_id": "",
    "create_request": {},
    "needs_alert": false,
    "alert_entry": buildAlertEntry("", external_reference, correlation_id),
  };

  if (external_reference === "" || normalizeString(order.po_number) === "") {
    output.decision = "invalid_request";
    return output;
  }

  const contract = isPlainObject(input.lookup_contract) ? input.lookup_contract : {};
  if (contract.ok !== true) return output;

  const body = isPlainObject(contract.body) ? contract.body : {};
  const matches = Array.isArray(body.orders) ? body.orders.filter(isPlainObject) : [];

  if (matches.length === 0) {
    output.should_create = true;
    output.decision = "create";
    output.create_request = {
      "action": "orders.create",
      "external_reference": external_reference,
      "order": order,
      "fault": normalizeString(input.create_fault) || "none",
      "request_key": external_reference,
    };
    return output;
  }

  if (matches.length === 1 && comparableOrder(matches[0].order) === comparableOrder(order)) {
    output.decision = "already_exists";
    output.existing_order_id = normalizeString(matches[0].order_id);
    return output;
  }

  output.decision = "conflict";
  output.needs_alert = true;
  output.alert_entry = buildAlertEntry(
    matches.length > 1
      ? String(matches.length) + " destination orders share this external reference."
      : "The destination order for this external reference has different field values.",
    external_reference,
    correlation_id
  );
  return output;
};
