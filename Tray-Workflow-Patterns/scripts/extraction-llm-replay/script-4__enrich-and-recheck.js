/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script is the rule-driven enrichment stage, separate from the
 * model: it applies the sender's customer profile in a fixed order and
 * then re-checks the complete order with code.
 *
 * DESCRIPTION:
 * 0) Selects the profile by exact sender domain, else "default".
 * 1) Fallbacks: fill only fields the document did not provide.
 * 2) Derived values: delivery date = received date + profile lead days,
 *    only when still empty.
 * 3) Overrides: profile rules that always win (logged with before/after).
 * 4) Totals: line totals and order total, rounded to cents.
 * 5) Re-check: supplier matches the profile, codes are in the
 *    destination's lists, the date is real and not in the past, totals add
 *    up. Any failure rejects the order (no model involved here).
 *
 * EXTERNAL USAGE:
 * - input.reference_contract: destination lists used for the re-check.
 *
 * EXPECTED INPUT:
 * - input.extraction: object, grounded extraction.
 * - input.sender_domain: string.
 * - input.received_at: string, ISO timestamp.
 * - input.reference_contract: object, shared hop contract.
 * - input.unit_id: string.
 *
 * OUTPUT:
 * - "valid": boolean.
 * - "errors": array of strings.
 * - "profile_id": string.
 * - "enrichment_log": array of { step, field, rule, before, after }.
 * - "order": object, the order to create (empty unless valid).
 * - "external_reference": string, stable per unit (find-before-create key).
 * -----------------------------------------------------------
 */

const PROFILES = {
  "northwind.example": {
    "expected_supplier": "Northwind Fasteners",
    "fallbacks": { "currency": "USD", "ship_to_code": "SPR-DOCK-1" },
    "delivery_lead_days": 14,
    // Receiving rule: Northwind deliveries always go to dock 4.
    "overrides": { "ship_to_code": "SPR-DOCK-4" },
  },
  "globex.example": {
    "expected_supplier": "Globex Industrial",
    "fallbacks": { "currency": "EUR", "ship_to_code": "RIV-MAIN" },
    "delivery_lead_days": 21,
    "overrides": {},
  },
  "default": {
    "expected_supplier": "",
    "fallbacks": {},
    "delivery_lead_days": 30,
    "overrides": {},
  },
};
const FALLBACK_FIELDS = ["currency", "ship_to_code"];
const OVERRIDE_FIELDS = ["currency", "ship_to_code"];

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

function stringList(value) {
  return Array.isArray(value) ? value.filter(function (item) { return typeof item === "string"; }) : [];
}

function roundCents(value) {
  return Math.round(value * 100) / 100;
}

function addDays(iso_timestamp, days) {
  const date = new Date(iso_timestamp);
  date.setUTCDate(date.getUTCDate() + days);
  return date.toISOString().slice(0, 10);
}

// ----------------------------
// END: Helpers
// ----------------------------

exports.step = function (input) {
  const extraction = isPlainObject(input.extraction) ? input.extraction : {};
  const unit_id = normalizeString(input.unit_id);
  const received_at = normalizeString(input.received_at);
  const sender_domain = normalizeString(input.sender_domain).toLowerCase();
  const profile_id = Object.prototype.hasOwnProperty.call(PROFILES, sender_domain) ? sender_domain : "default";
  const profile = PROFILES[profile_id];
  const output = {
    "valid": false,
    "errors": [],
    "profile_id": profile_id,
    "enrichment_log": [],
    "order": {},
    "external_reference": unit_id === "" ? "" : "acme-order-" + unit_id,
  };

  try {
    const order = {
      "po_number": normalizeString(extraction.po_number),
      "supplier_name": normalizeString(extraction.supplier_name),
      "currency": normalizeString(extraction.currency),
      "requested_delivery_date": normalizeString(extraction.requested_delivery_date),
      "ship_to_code": normalizeString(extraction.ship_to_code),
      "lines": (Array.isArray(extraction.lines) ? extraction.lines : []).filter(isPlainObject).map(function (line) {
        return {
          "sku": normalizeString(line.sku),
          "description": normalizeString(line.description),
          "quantity": line.quantity,
          "unit_code": normalizeString(line.unit_code),
          "unit_price": line.unit_price,
          "line_total": 0,
        };
      }),
      "order_total": 0,
    };

    // 1) Fallbacks: only empty fields.
    for (const field_name of FALLBACK_FIELDS) {
      const fallback_value = profile.fallbacks[field_name];
      if (order[field_name] === "" && typeof fallback_value === "string") {
        order[field_name] = fallback_value;
        output.enrichment_log.push({ "step": 1, "field": field_name, "rule": "fallback:" + profile_id, "before": "", "after": fallback_value });
      }
    }

    // 2) Derived delivery date.
    if (order.requested_delivery_date === "" && !Number.isNaN(Date.parse(received_at))) {
      order.requested_delivery_date = addDays(received_at, profile.delivery_lead_days);
      output.enrichment_log.push({ "step": 2, "field": "requested_delivery_date", "rule": "lead_days:" + String(profile.delivery_lead_days), "before": "", "after": order.requested_delivery_date });
    }

    // 3) Overrides: always win.
    for (const field_name of OVERRIDE_FIELDS) {
      const override_value = profile.overrides[field_name];
      if (typeof override_value === "string" && order[field_name] !== override_value) {
        output.enrichment_log.push({ "step": 3, "field": field_name, "rule": "override:" + profile_id, "before": order[field_name], "after": override_value });
        order[field_name] = override_value;
      }
    }

    // 4) Totals.
    let order_total = 0;
    for (const line of order.lines) {
      line.line_total = typeof line.quantity === "number" && typeof line.unit_price === "number" ? roundCents(line.quantity * line.unit_price) : 0;
      order_total += line.line_total;
    }
    order.order_total = roundCents(order_total);

    // 5) Re-check by code.
    const reference_contract = isPlainObject(input.reference_contract) ? input.reference_contract : {};
    const reference_body = isPlainObject(reference_contract.body) ? reference_contract.body : {};
    const units = stringList(reference_body.units);
    const currencies = stringList(reference_body.currencies);
    const sites = stringList(reference_body.sites);
    const errors = output.errors;

    if (unit_id === "") errors.push("unit_id is required to build the external reference.");
    if (!/^PO-\d{4,10}$/.test(order.po_number)) errors.push("po_number is missing after extraction.");
    if (profile.expected_supplier !== "" && order.supplier_name !== profile.expected_supplier) {
      errors.push("supplier_name '" + order.supplier_name + "' does not match the " + profile_id + " profile ('" + profile.expected_supplier + "').");
    }
    if (!currencies.includes(order.currency)) errors.push("currency is missing or not accepted by the destination after enrichment.");
    if (!sites.includes(order.ship_to_code)) errors.push("ship_to_code is missing or not accepted by the destination after enrichment.");
    const received_date = Number.isNaN(Date.parse(received_at)) ? "" : new Date(received_at).toISOString().slice(0, 10);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(order.requested_delivery_date) || (received_date !== "" && order.requested_delivery_date < received_date)) {
      errors.push("requested_delivery_date " + (order.requested_delivery_date || "(empty)") + " is missing or before the email date.");
    }
    if (order.lines.length === 0) errors.push("order has no lines.");
    order.lines.forEach(function (line, index) {
      if (line.sku === "") errors.push("lines[" + String(index) + "].sku is empty.");
      if (!Number.isInteger(line.quantity) || line.quantity <= 0) errors.push("lines[" + String(index) + "].quantity is not a positive integer.");
      if (typeof line.unit_price !== "number" || line.unit_price < 0) errors.push("lines[" + String(index) + "].unit_price is invalid.");
      if (!units.includes(line.unit_code)) errors.push("lines[" + String(index) + "].unit_code is not accepted by the destination.");
    });
    const recomputed = roundCents(order.lines.reduce(function (sum, line) { return sum + line.line_total; }, 0));
    if (recomputed !== order.order_total) errors.push("order_total does not equal the sum of line totals.");

    output.valid = errors.length === 0;
    if (output.valid) output.order = order;
    return output;
  } catch {
    output.valid = false;
    output.errors = ["Unexpected failure during enrichment."];
    return output;
  }
};
