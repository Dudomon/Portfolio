/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script simulates the external Acme Supply providers (identity, LLM,
 * reference data and order API) inside the Tray workspace, including
 * failures on demand, and returns the reply plus the new provider state.
 *
 * DESCRIPTION:
 * 0) Environment guard: the caller's x-acme-environment must equal this
 *    provider's configured environment, checked before any action (409).
 * 1) Routes on "action": auth.login, llm.extract, reference.list,
 *    orders.create, orders.lookup. Anything else returns 404.
 * 2) Requires a mock access token in the Authorization header for every action except auth.login.
 * 3) Applies the request's "fault" (see FAULTS below). "once" faults are
 *    counted per request_key in the stored state, so a retry succeeds.
 * 4) orders.create is deliberately NOT idempotent: every successful call
 *    creates a new order. Callers must find-before-create and reconcile.
 *
 * EXTERNAL USAGE:
 * - input.state: Project storage value written by this workflow; holds the
 *   created orders and the fault counters.
 *
 * EXPECTED INPUT:
 * - input.body: object, webhook request body.
 * - input.headers: object, webhook request headers.
 * - input.state: object, stored provider state.
 * - input.environment: string, Config Data acme_environment.
 * - input.delay_seconds: string or number, Config Data mock_delay_seconds.
 *
 * OUTPUT:
 * - "status_code": number, HTTP status for the trigger reply.
 * - "body": object, or string for the "malformed" fault.
 * - "state_changed": boolean, the state must be written back.
 * - "state": object, the provider state to store.
 * - "should_delay": boolean, wait before replying.
 * - "delay_seconds": number, seconds to wait (0 = none).
 * -----------------------------------------------------------
 */

const REPLAY_MARKER = "VALIDATION ERRORS FROM PREVIOUS ATTEMPT";
const DOCUMENT_START = "<<<DOCUMENT";
const DOCUMENT_END = "DOCUMENT>>>";
const TOKEN_PREFIX = "mock-";
const TOKEN_LIFETIME_SECONDS = 3600;
const DEFAULT_DELAY_SECONDS = 30;
const MAX_DELAY_SECONDS = 120;

// Faults a caller may request per action. Anything else is ignored.
const FAULTS = {
  "llm.extract": ["none", "server_error_once", "delay", "malformed"],
  "orders.create": ["none", "rate_limited_once", "server_error", "delay", "lost_response", "malformed", "reject"],
  "orders.lookup": ["none", "server_error"],
  "reference.list": ["none", "server_error_once"],
};

// The destination's own reference lists. "L" (litre) is deliberately not
// accepted, so a correct mapping to an unsupported code is still rejected.
const REFERENCE_DATA = {
  "units": ["EA", "BX", "CS", "KG", "M"],
  "currencies": ["USD", "EUR", "GBP"],
  "sites": ["SPR-DOCK-1", "SPR-DOCK-4", "RIV-MAIN"],
};

const MODELS = {
  "acme-extract-v2": { "status": "active", "message": "" },
  "acme-extract-v1": { "status": "deprecated", "message": "Model acme-extract-v1 is deprecated and will be retired on 2027-03-31; migrate to acme-extract-v2." },
  "acme-extract-v0": { "status": "retired", "message": "Model acme-extract-v0 was retired on 2026-10-01 and no longer accepts requests; use acme-extract-v2." },
};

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

function parseInteger(value) {
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string" && /^\d+$/.test(value.trim())) return Number(value.trim());
  return null;
}

function lowerCaseHeaders(raw_headers) {
  const headers = {};
  if (!isPlainObject(raw_headers)) return headers;
  for (const header_name of Object.keys(raw_headers)) {
    headers[header_name.toLowerCase()] = raw_headers[header_name];
  }
  return headers;
}

function normalizeState(raw_state) {
  const state = isPlainObject(raw_state) ? raw_state : {};
  return {
    "orders": Array.isArray(state.orders) ? state.orders.slice() : [],
    "fault_hits": isPlainObject(state.fault_hits) ? Object.assign({}, state.fault_hits) : {},
    "order_sequence": Number.isInteger(state.order_sequence) ? state.order_sequence : 0,
  };
}

function hasMockBearer(headers) {
  const authorization = normalizeString(headers["authorization"]);
  return authorization.startsWith("Bearer " + TOKEN_PREFIX)
    && authorization.length > ("Bearer " + TOKEN_PREFIX).length;
}

function pickFault(action, value) {
  const allowed = FAULTS[action] || ["none"];
  const fault = normalizeString(value);
  return allowed.includes(fault) ? fault : "none";
}

function buildMockToken() {
  const random_part = Math.random().toString(36).slice(2, 12);
  return TOKEN_PREFIX + Date.now().toString(36) + "-" + random_part;
}

// ----------------------------
// END: Helpers
// ----------------------------

// ----------------------------
// Simulated LLM
// Reads the labelled lines of the document embedded in the prompt and
// answers in the { "value", "source" } format the prompt asks for.
// ----------------------------

function extractDocument(prompt) {
  const start = prompt.indexOf(DOCUMENT_START);
  const end = prompt.indexOf(DOCUMENT_END);
  if (start === -1 || end <= start) return "";
  return prompt.slice(start + DOCUMENT_START.length, end).trim();
}

function field(value, source) {
  return { "value": value, "source": source };
}

function findLabelled(lines, labels) {
  for (const line of lines) {
    const separator = line.indexOf(":");
    if (separator === -1) continue;
    const label = line.slice(0, separator).trim().toLowerCase();
    if (labels.includes(label)) {
      const value = line.slice(separator + 1).trim();
      if (value !== "") return field(value, line.trim());
    }
  }
  return field(null, null);
}

function parseItemLine(line) {
  // Format: "- SKU <sku> | <description> | qty <n> | unit <uom> | price <p>"
  const source = line.replace(/^-\s*/, "").trim();
  const parts = source.split("|").map(function (part) { return part.trim(); });
  if (parts.length !== 5 || !parts[0].startsWith("SKU ")) return null;
  return {
    "sku": field(parts[0].slice(4).trim(), source),
    "description": field(parts[1], source),
    "quantity": field(parts[2].replace(/^qty\s+/i, ""), source),
    "unit_of_measure": field(parts[3].replace(/^unit\s+/i, ""), source),
    "unit_price": field(parts[4].replace(/^price\s+/i, ""), source),
  };
}

function buildFaithfulAnswer(document_text) {
  const lines = document_text.split("\n");
  const items = [];
  for (const line of lines) {
    if (!line.trim().startsWith("-")) continue;
    const item = parseItemLine(line.trim());
    if (item !== null) items.push(item);
  }
  return {
    "po_number": findLabelled(lines, ["po number", "purchase order"]),
    "supplier_name": findLabelled(lines, ["supplier"]),
    "currency": findLabelled(lines, ["currency"]),
    "requested_delivery_date": findLabelled(lines, ["deliver by", "delivery date"]),
    "ship_to": findLabelled(lines, ["ship to"]),
    "lines": items,
  };
}

// The two classic failures: an "improved" value that is not in the source
// and prose around the JSON.
function buildImprovedAnswerText(document_text) {
  const answer = buildFaithfulAnswer(document_text);
  if (answer.supplier_name.value !== null) {
    answer.supplier_name = field(answer.supplier_name.value + " Inc.", answer.supplier_name.source);
  }
  return "Here is the extracted order:\n" + JSON.stringify(answer) + "\nI corrected the supplier's legal name.";
}

// ----------------------------
// END: Simulated LLM
// ----------------------------

// ----------------------------
// Action Handlers
// Each returns { status_code, body, delay_seconds }.
// ----------------------------

function reply(status_code, body) {
  return { "status_code": status_code, "body": body, "delay_seconds": 0 };
}

function errorReply(status_code, code, message) {
  return reply(status_code, { "error": { "code": code, "message": message } });
}

function isFirstHit(state, request_key) {
  const hits = Number.isInteger(state.fault_hits[request_key]) ? state.fault_hits[request_key] : 0;
  state.fault_hits[request_key] = hits + 1;
  return hits === 0;
}

function handleLogin(body) {
  if (normalizeString(body.client_id) === "") {
    return errorReply(400, "missing_client_id", "client_id is required.");
  }
  return reply(200, {
    "access_token": buildMockToken(),
    "token_type": "Bearer",
    "expires_in": TOKEN_LIFETIME_SECONDS,
  });
}

function handleExtract(body, state, fault, delay_seconds) {
  const model = normalizeString(body.model);
  const model_info = MODELS[model];
  if (model_info === undefined) {
    return errorReply(404, "model_not_found", "Model " + (model || "(empty)") + " does not exist.");
  }
  if (model_info.status === "retired") {
    return errorReply(410, "model_retired", model_info.message);
  }

  const prompt = normalizeString(body.prompt);
  const attempt = body.attempt;
  if (prompt === "" || !Number.isInteger(attempt) || attempt < 1) {
    return errorReply(400, "invalid_request", "prompt and a positive integer attempt are required.");
  }

  const request_key = normalizeString(body.request_key) || "llm-unkeyed";
  if (fault === "server_error_once" && isFirstHit(state, request_key)) {
    return errorReply(503, "model_overloaded", "The model is overloaded, try again.");
  }
  if (fault === "malformed") return reply(200, "<html><body>upstream proxy error</body></html>");

  const document_text = extractDocument(prompt);
  const behavior = normalizeString(body.behavior);
  const has_replay_context = prompt.includes(REPLAY_MARKER);
  let output_text = JSON.stringify(buildFaithfulAnswer(document_text));
  if (behavior === "always_invalid" || (behavior === "needs_repair" && !has_replay_context)) {
    output_text = buildImprovedAnswerText(document_text);
  }

  const result = reply(200, {
    "model": model,
    "attempt": attempt,
    "output_text": output_text,
    "warnings": model_info.status === "deprecated" ? [{ "code": "model_deprecated", "message": model_info.message }] : [],
  });
  if (fault === "delay") result.delay_seconds = delay_seconds;
  return result;
}

function handleReference(body, state, fault) {
  const request_key = normalizeString(body.request_key) || "reference-unkeyed";
  if (fault === "server_error_once" && isFirstHit(state, request_key)) {
    return errorReply(503, "reference_unavailable", "Reference data is temporarily unavailable.");
  }
  return reply(200, {
    "units": REFERENCE_DATA.units.slice(),
    "currencies": REFERENCE_DATA.currencies.slice(),
    "sites": REFERENCE_DATA.sites.slice(),
  });
}

function handleCreateOrder(body, state, fault, delay_seconds) {
  const external_reference = normalizeString(body.external_reference);
  const order = isPlainObject(body.order) ? body.order : {};
  if (fault === "reject" || external_reference === "" || normalizeString(order.po_number) === "") {
    return errorReply(422, "invalid_order", "external_reference and order.po_number are required.");
  }
  if (fault === "rate_limited_once" && isFirstHit(state, "create:" + external_reference)) {
    return errorReply(429, "rate_limited", "Too many requests; retry later.");
  }
  if (fault === "server_error") {
    return errorReply(503, "service_unavailable", "Order service is temporarily unavailable.");
  }

  state.order_sequence += 1;
  const order_id = "ORD-" + String(100000 + state.order_sequence);
  state.orders.push({
    "order_id": order_id,
    "external_reference": external_reference,
    "order": order,
    "created_at": new Date().toISOString(),
  });

  // The write above has happened in every branch below.
  if (fault === "lost_response") return errorReply(502, "bad_gateway", "Upstream connection closed before the response was sent.");
  if (fault === "malformed") return reply(200, "<html><body>gateway timeout page</body></html>");
  const result = reply(201, { "order_id": order_id, "status": "created", "external_reference": external_reference });
  if (fault === "delay") result.delay_seconds = delay_seconds;
  return result;
}

function handleLookup(body, state, fault) {
  if (fault === "server_error") {
    return errorReply(503, "service_unavailable", "Order search is temporarily unavailable.");
  }
  const external_reference = normalizeString(body.external_reference);
  if (external_reference === "") {
    return errorReply(400, "invalid_request", "external_reference is required.");
  }
  const matches = state.orders.filter(function (record) {
    return record.external_reference === external_reference;
  });
  return reply(200, { "found": matches.length > 0, "orders": matches });
}

// ----------------------------
// END: Action Handlers
// ----------------------------

exports.step = function (input) {
  const original_state_text = JSON.stringify(normalizeState(input.state));
  const state = normalizeState(input.state);

  function finish(result) {
    const state_changed = JSON.stringify(state) !== original_state_text;
    const body = isPlainObject(result.body)
      ? Object.assign({}, result.body, { "environment": normalizeString(input.environment) })
      : result.body;
    return {
      "status_code": result.status_code,
      "body": body,
      "state_changed": state_changed,
      "state": state,
      "should_delay": result.delay_seconds > 0,
      "delay_seconds": result.delay_seconds,
    };
  }

  try {
    const body = isPlainObject(input.body) ? input.body : {};
    const headers = lowerCaseHeaders(input.headers);
    const action = normalizeString(body.action);

    // ----------------------------
    // Environment Guard
    // ----------------------------
    const environment = normalizeString(input.environment);
    if (environment === "") {
      return finish(errorReply(503, "provider_not_configured", "Provider environment is not configured."));
    }
    if (normalizeString(headers["x-acme-environment"]) !== environment) {
      return finish(errorReply(409, "environment_mismatch", "Request environment does not match provider environment " + environment + "."));
    }

    if (action === "auth.login") return finish(handleLogin(body));
    if (!["llm.extract", "reference.list", "orders.create", "orders.lookup"].includes(action)) {
      return finish(errorReply(404, "unknown_action", "Unknown action."));
    }
    if (!hasMockBearer(headers)) {
      return finish(errorReply(401, "unauthorized", "A mock access token is required."));
    }

    const fault = pickFault(action, body.fault);
    const delay_value = parseInteger(input.delay_seconds);
    const delay_seconds = delay_value !== null && delay_value > 0 && delay_value <= MAX_DELAY_SECONDS ? delay_value : DEFAULT_DELAY_SECONDS;

    if (action === "llm.extract") return finish(handleExtract(body, state, fault, delay_seconds));
    if (action === "reference.list") return finish(handleReference(body, state, fault));
    if (action === "orders.create") return finish(handleCreateOrder(body, state, fault, delay_seconds));
    return finish(handleLookup(body, state, fault));
  } catch {
    return finish(errorReply(500, "mock_failure", "Unexpected mock provider failure."));
  }
};
