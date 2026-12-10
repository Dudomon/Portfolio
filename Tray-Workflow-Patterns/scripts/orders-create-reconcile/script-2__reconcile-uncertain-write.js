/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script reconciles an uncertain order creation (timeout, 5xx or an
 * unreadable reply) with a read-only lookup and exact field comparison.
 *
 * DESCRIPTION:
 * 0) Lookup failed: still_unknown.
 * 1) Exactly one order with exactly the same fields: confirmed_created.
 * 2) No order: confirmed_absent; the create did not happen and a retry is
 *    safe.
 * 3) Several orders, or one with different fields: still_unknown.
 * 4) still_unknown alerts with do_not_replay; confirmed_absent alerts so
 *    the single failure is recorded once (the hop did not record it,
 *    because it was uncertain when it happened).
 *
 * EXTERNAL USAGE:
 * - input.lookup_contract: shared hop contract for orders.lookup.
 * - input.create_contract: shared hop contract for the uncertain create.
 *
 * EXPECTED INPUT:
 * - input.lookup_contract: object.
 * - input.create_contract: object.
 * - input.order: object, the order that was sent.
 * - input.external_reference: string.
 * - input.correlation_id: string.
 *
 * OUTPUT:
 * - "outcome": string, "confirmed_created" | "confirmed_absent" |
 *   "still_unknown".
 * - "order_id": string.
 * - "safe_to_retry": boolean.
 * - "needs_alert": boolean.
 * - "alert_entry": object.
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

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const external_reference = normalizeString(input.external_reference);
  const create_contract = isPlainObject(input.create_contract) ? input.create_contract : {};
  const lookup_contract = isPlainObject(input.lookup_contract) ? input.lookup_contract : {};
  const create_status = typeof create_contract.status_code === "number" && create_contract.status_code > 0
    ? create_contract.status_code
    : 0;
  const provider_text = normalizeString(create_contract.provider_message).replace(/[.\s]+$/, "");
  const create_failure = (normalizeString(create_contract.classification) || "unknown failure").replace(/_/g, " ")
    + (provider_text === "" ? "" : " (" + provider_text + ")");

  let outcome = "still_unknown";
  let order_id = "";
  let summary = "";

  if (lookup_contract.ok !== true) {
    summary = "orders.create ended with " + create_failure + " and the reconciliation lookup also failed; the order may or may not exist.";
  } else {
    const body = isPlainObject(lookup_contract.body) ? lookup_contract.body : {};
    const matches = Array.isArray(body.orders) ? body.orders.filter(isPlainObject) : [];
    if (matches.length === 0) {
      outcome = "confirmed_absent";
      summary = "orders.create ended with " + create_failure + "; reconciliation confirmed no order was created, so a retry is safe.";
    } else if (matches.length === 1 && comparableOrder(matches[0].order) === comparableOrder(input.order)) {
      outcome = "confirmed_created";
      order_id = normalizeString(matches[0].order_id);
    } else {
      summary = "orders.create ended with " + create_failure + " and reconciliation found "
        + String(matches.length) + " order(s) that do not exactly match the request.";
    }
  }

  const needs_alert = outcome !== "confirmed_created";
  return {
    "outcome": outcome,
    "order_id": order_id,
    "safe_to_retry": outcome === "confirmed_absent",
    "needs_alert": needs_alert,
    "alert_entry": {
      "source_workflow": "[DEMO] Orders - Create With Reconciliation",
      "stage": "order_reconciliation",
      "error_type": needs_alert ? normalizeString(create_contract.classification) || "unknown_failure" : "",
      "service": "Acme order API",
      "operation": "orders.create",
      "status_code": create_status,
      // The provider's message is quoted inside the summary, which also
      // carries the reconciliation result; the record sentence uses it.
      "provider_message": "",
      "summary": summary,
      "business_reference": external_reference,
      "correlation_id": normalizeString(input.correlation_id),
      "severity": "error",
      "do_not_replay": outcome === "still_unknown",
      "details": { "reconciliation": outcome },
    },
  };
};
