/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script converges every path of the order workflow into one outcome
 * for the caller.
 *
 * DESCRIPTION:
 * 0) Find-before-create decisions: already_exists, conflict, lookup_failed,
 *    invalid request.
 * 1) Create results: order_created; a definitive failure becomes
 *    order_rejected (4xx) or provider_failed; an uncertain failure takes
 *    the reconciliation outcome.
 * 2) Sets do_not_replay and safe_to_replay for the queue.
 *
 * EXTERNAL USAGE:
 * - input.create_contract: shared hop contract for orders.create.
 *
 * EXPECTED INPUT:
 * - input.decision: object, find-before-create result.
 * - input.create_contract: object or {} when create was not attempted.
 * - input.reconciliation: object or {} when not needed.
 *
 * OUTPUT:
 * - "outcome": object { status, order_id, do_not_replay, safe_to_replay,
 *   message }.
 * -----------------------------------------------------------
 */

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalizeString(value) {
  if (typeof value !== "string") return "";
  return value.trim();
}

function outcome(status, order_id, message) {
  return {
    "status": status,
    "order_id": order_id,
    "do_not_replay": status === "still_unknown" || status === "conflict",
    "safe_to_replay": ["confirmed_absent", "lookup_failed", "provider_failed"].includes(status),
    "message": message,
  };
}

exports.step = function (input) {
  const decision = isPlainObject(input.decision) ? input.decision : {};
  const create_contract = isPlainObject(input.create_contract) ? input.create_contract : {};
  const reconciliation = isPlainObject(input.reconciliation) ? input.reconciliation : {};
  const decision_name = normalizeString(decision.decision);

  if (decision_name === "already_exists") {
    return { "outcome": outcome("already_exists", normalizeString(decision.existing_order_id), "Order already existed; nothing was created.") };
  }
  if (decision_name === "conflict") {
    return { "outcome": outcome("conflict", "", "Destination holds a conflicting order for this reference; check it before any replay.") };
  }
  if (decision_name === "invalid_request") {
    return { "outcome": outcome("order_rejected", "", "Order request is missing its external reference or PO number.") };
  }
  if (decision_name !== "create") {
    return { "outcome": outcome("lookup_failed", "", "Find-before-create lookup failed; nothing was created.") };
  }

  if (create_contract.ok === true) {
    const body = isPlainObject(create_contract.body) ? create_contract.body : {};
    return { "outcome": outcome("order_created", normalizeString(body.order_id), "Order created.") };
  }
  if (create_contract.uncertain === true) {
    const reconciled = normalizeString(reconciliation.outcome) || "still_unknown";
    const messages = {
      "confirmed_created": "Create reply was lost but reconciliation confirmed the order exists.",
      "confirmed_absent": "Create failed and reconciliation confirmed no order exists; safe to replay.",
      "still_unknown": "Create outcome is unknown; do not replay before checking the destination.",
    };
    return { "outcome": outcome(reconciled, normalizeString(reconciliation.order_id), messages[reconciled] || messages.still_unknown) };
  }
  const classification = normalizeString(create_contract.classification);
  if (classification === "rejected") {
    return { "outcome": outcome("order_rejected", "", "Order API rejected the order (" + classification + ").") };
  }
  return { "outcome": outcome("provider_failed", "", "Order API failed before acting (" + (classification || "unknown") + ").") };
};
