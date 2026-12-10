/**
 * -----------------------------------------------------------
 * SCRIPT RECAP:
 * This script is the deterministic gate after the model: it checks the
 * model lifecycle, grounds every extracted value in the source document,
 * converts values with code, maps enum values to the destination's own
 * lists, and plans at most one self-repair replay.
 * The same body runs for attempt 1 and for the single repair attempt.
 *
 * DESCRIPTION:
 * 0) Lifecycle: a retired/unknown model stops with the provider's message;
 *    a deprecation warning is passed on; other provider failures stop.
 * 1) Parses the answer; text outside the JSON object is an error.
 * 2) Grounding: each non-null value's "source" must occur in the document
 *    and the value must occur, whole-word, inside its source. A value the
 *    model "improved" is rejected, never kept.
 * 3) Conversion by code: PO number, quantity, price, date (ambiguous
 *    numeric dates are rejected).
 * 4) Enum mapping: normalize case, punctuation and spacing, then look the
 *    whole string up in a mapping table; the code must also be in the
 *    destination's list. Unknown values are rejected with their original
 *    text and are never guessed.
 * 5) Repair: if attempt 1 has data errors, build one replay request with
 *    the errors appended. Attempt 2 never repairs again.
 *
 * EXTERNAL USAGE:
 * - input.llm_contract: shared hop contract for llm.extract (model answer,
 *   provider status, deprecation warnings).
 * - input.reference_contract: shared hop contract for reference.list
 *   (destination units, currencies, sites).
 *
 * EXPECTED INPUT:
 * - input.llm_contract: object.
 * - input.reference_contract: object.
 * - input.document_text: string.
 * - input.sent_request: object, the llm.extract body of this attempt.
 * - input.base_prompt: string.
 * - input.fallback_model: string.
 *
 * OUTPUT:
 * - "attempt": number.
 * - "valid": boolean.
 * - "stop_reason": string, "" | "model_retired" | "provider_failed" |
 *   "reference_failed" | "invalid_data".
 * - "provider_classification": string, hop classification when stopped.
 * - "needs_repair": boolean.
 * - "repair_request": object, replay body (empty unless needs_repair).
 * - "errors": array of strings.
 * - "extraction": object, typed and grounded values (empty unless valid).
 * - "lifecycle": object { model, status, provider_message, fallback_model }.
 * -----------------------------------------------------------
 */

const MAX_ATTEMPTS = 2;
const REPLAY_MARKER = "VALIDATION ERRORS FROM PREVIOUS ATTEMPT";
const SINGLE_FIELDS = ["po_number", "supplier_name", "currency", "requested_delivery_date", "ship_to"];
const LINE_FIELDS = ["sku", "description", "quantity", "unit_of_measure", "unit_price"];
const REQUIRED_SINGLE_FIELDS = ["po_number", "supplier_name"];
const REQUIRED_LINE_FIELDS = ["sku", "quantity", "unit_of_measure", "unit_price"];
const MONTHS = {
  "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
  "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
  "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
  "dec": 12, "december": 12,
};

// Mapping tables: normalized source text -> destination code. Versioned
// with the code and covered by the offline evaluation set.
const UNIT_MAPPING = {
  "ea": "EA", "each": "EA", "pc": "EA", "pcs": "EA", "piece": "EA", "pieces": "EA", "unit": "EA", "units": "EA",
  "bx": "BX", "box": "BX", "boxes": "BX",
  "cs": "CS", "case": "CS", "cases": "CS",
  "kg": "KG", "kgs": "KG", "kilo": "KG", "kilos": "KG", "kilogram": "KG", "kilograms": "KG",
  "m": "M", "meter": "M", "meters": "M", "metre": "M", "metres": "M",
  "l": "L", "liter": "L", "liters": "L", "litre": "L", "litres": "L",
};
const CURRENCY_MAPPING = {
  "usd": "USD", "us dollar": "USD", "us dollars": "USD", "us$": "USD",
  "eur": "EUR", "euro": "EUR", "euros": "EUR", "€": "EUR",
  "gbp": "GBP", "pound sterling": "GBP", "pounds sterling": "GBP", "£": "GBP",
};
const SITE_MAPPING = {
  "springfield dock 1": "SPR-DOCK-1", "dock 1 springfield": "SPR-DOCK-1",
  "springfield dock 4": "SPR-DOCK-4", "dock 4 springfield": "SPR-DOCK-4",
  "riverside main warehouse": "RIV-MAIN", "riverside main": "RIV-MAIN",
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

function collapseWhitespace(text) {
  return text.replace(/\s+/g, " ").trim();
}

// Case, punctuation and spacing only. Whole-string lookup happens after.
function normalizeToken(text) {
  return collapseWhitespace(text.toLowerCase().replace(/[.,;:()'"\-_/]/g, " "));
}

function isWordChar(character) {
  return /[A-Za-z0-9]/.test(character);
}

function containsWhole(haystack, needle) {
  let from_index = 0;
  while (from_index <= haystack.length) {
    const found = haystack.indexOf(needle, from_index);
    if (found === -1) return false;
    const before = found === 0 ? "" : haystack[found - 1];
    const after = haystack[found + needle.length] || "";
    const starts_clean = before === "" || !isWordChar(before) || !isWordChar(needle[0]);
    const ends_clean = after === "" || !isWordChar(after) || !isWordChar(needle[needle.length - 1]);
    if (starts_clean && ends_clean) return true;
    from_index = found + 1;
  }
  return false;
}

function quote(text) {
  return "'" + String(text).slice(0, 120) + "'";
}

function parseAnswer(output_text, errors) {
  const trimmed = output_text.trim();
  const first_brace = trimmed.indexOf("{");
  const last_brace = trimmed.lastIndexOf("}");
  if (first_brace === -1 || last_brace <= first_brace) {
    errors.push("The answer does not contain a JSON object.");
    return null;
  }
  if (first_brace !== 0 || last_brace !== trimmed.length - 1) {
    errors.push("The answer has text outside the JSON object; return the JSON object only.");
  }
  try {
    const parsed = JSON.parse(trimmed.slice(first_brace, last_brace + 1));
    if (isPlainObject(parsed)) return parsed;
    errors.push("The JSON value is not an object.");
    return null;
  } catch {
    errors.push("The answer is not valid JSON.");
    return null;
  }
}

// Returns the value string, or null when absent. Records grounding errors.
function groundedValue(raw_field, label, document_normalized, errors) {
  if (!isPlainObject(raw_field)) {
    errors.push(label + " must be an object with value and source.");
    return null;
  }
  if (raw_field.value === null || raw_field.value === undefined) return null;
  if (typeof raw_field.value !== "string" || typeof raw_field.source !== "string") {
    errors.push(label + " value and source must be strings (or both null).");
    return null;
  }
  const value = collapseWhitespace(raw_field.value);
  const source = collapseWhitespace(raw_field.source);
  if (value === "") return null;
  if (source === "" || !document_normalized.includes(source)) {
    errors.push(label + " source " + quote(raw_field.source) + " does not appear in the document.");
    return null;
  }
  if (!containsWhole(source, value)) {
    errors.push(label + " value " + quote(raw_field.value) + " is not written in its source " + quote(raw_field.source) + "; copy values exactly.");
    return null;
  }
  return value;
}

function parseQuantity(text) {
  if (!/^\d{1,3}(,\d{3})*$|^\d+$/.test(text)) return null;
  const quantity = Number(text.replace(/,/g, ""));
  return Number.isInteger(quantity) && quantity > 0 && quantity <= 1000000 ? quantity : null;
}

function parsePrice(text) {
  const stripped = text.replace(/^(US\$|\$|€|£|USD|EUR|GBP)\s*/i, "");
  if (!/^\d+(\.\d{1,2})?$/.test(stripped)) return null;
  return Number(stripped);
}

function isoDate(year, month, day) {
  const date = new Date(Date.UTC(year, month - 1, day));
  if (date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day) return null;
  return date.toISOString().slice(0, 10);
}

function parseDate(text) {
  let match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(text);
  if (match) return isoDate(Number(match[1]), Number(match[2]), Number(match[3]));
  match = /^(\d{1,2}) ([A-Za-z]+)\.? (\d{4})$/.exec(text);
  if (match && MONTHS[match[2].toLowerCase()]) return isoDate(Number(match[3]), MONTHS[match[2].toLowerCase()], Number(match[1]));
  match = /^([A-Za-z]+)\.? (\d{1,2}),? (\d{4})$/.exec(text);
  if (match && MONTHS[match[1].toLowerCase()]) return isoDate(Number(match[3]), MONTHS[match[1].toLowerCase()], Number(match[2]));
  return null;
}

function mapEnum(text, mapping, destination_codes, label, errors) {
  const code = mapping[normalizeToken(text)];
  if (code === undefined) {
    errors.push(label + " " + quote(text) + " is not a known value; it was not mapped.");
    return "";
  }
  if (!destination_codes.includes(code)) {
    errors.push(label + " " + quote(text) + " maps to " + code + ", which the destination does not accept.");
    return "";
  }
  return code;
}

function stringList(value) {
  return Array.isArray(value) ? value.filter(function (item) { return typeof item === "string"; }) : [];
}

// ----------------------------
// END: Helpers
// ----------------------------

// ----------------------------
// Extraction Validation
// ----------------------------

function validateExtraction(answer, document_text, reference, errors) {
  const document_normalized = collapseWhitespace(document_text);
  const values = {};
  for (const field_name of SINGLE_FIELDS) {
    values[field_name] = groundedValue(answer[field_name], field_name, document_normalized, errors);
  }
  for (const field_name of REQUIRED_SINGLE_FIELDS) {
    if (values[field_name] === null && isPlainObject(answer[field_name]) && answer[field_name].value === null) {
      errors.push(field_name + " is required but was not found in the document.");
    }
  }

  const extraction = {
    "po_number": "",
    "supplier_name": values.supplier_name || "",
    "currency": "",
    "requested_delivery_date": "",
    "ship_to_text": values.ship_to || "",
    "ship_to_code": "",
    "lines": [],
  };

  if (values.po_number !== null) {
    if (/^po-\d{4,10}$/i.test(values.po_number)) extraction.po_number = values.po_number.toUpperCase();
    else errors.push("po_number " + quote(values.po_number) + " is not a PO-<digits> number.");
  }
  if (values.currency !== null) extraction.currency = mapEnum(values.currency, CURRENCY_MAPPING, reference.currencies, "currency", errors);
  if (values.ship_to !== null) extraction.ship_to_code = mapEnum(values.ship_to, SITE_MAPPING, reference.sites, "ship_to", errors);
  if (values.requested_delivery_date !== null) {
    const parsed_date = parseDate(values.requested_delivery_date);
    if (parsed_date === null) {
      errors.push("requested_delivery_date " + quote(values.requested_delivery_date) + " is not an unambiguous date (use 2027-01-15 or 15 Jan 2027).");
    } else {
      extraction.requested_delivery_date = parsed_date;
    }
  }

  const raw_lines = Array.isArray(answer.lines) ? answer.lines : [];
  if (raw_lines.length === 0) errors.push("lines must contain at least one item found in the document.");
  raw_lines.forEach(function (raw_line, index) {
    const label = "lines[" + String(index) + "]";
    if (!isPlainObject(raw_line)) {
      errors.push(label + " must be an object.");
      return;
    }
    const line_values = {};
    for (const field_name of LINE_FIELDS) {
      line_values[field_name] = groundedValue(raw_line[field_name], label + "." + field_name, document_normalized, errors);
    }
    for (const field_name of REQUIRED_LINE_FIELDS) {
      if (line_values[field_name] === null && isPlainObject(raw_line[field_name]) && raw_line[field_name].value === null) {
        errors.push(label + "." + field_name + " is required but was not found in the document.");
      }
    }
    const line = { "sku": line_values.sku || "", "description": line_values.description || "", "quantity": 0, "unit_code": "", "unit_source_text": line_values.unit_of_measure || "", "unit_price": 0 };
    if (line_values.quantity !== null) {
      const quantity = parseQuantity(line_values.quantity);
      if (quantity === null) errors.push(label + ".quantity " + quote(line_values.quantity) + " is not a positive whole number.");
      else line.quantity = quantity;
    }
    if (line_values.unit_price !== null) {
      const unit_price = parsePrice(line_values.unit_price);
      if (unit_price === null) errors.push(label + ".unit_price " + quote(line_values.unit_price) + " is not a price with at most 2 decimals.");
      else line.unit_price = unit_price;
    }
    if (line_values.unit_of_measure !== null) {
      line.unit_code = mapEnum(line_values.unit_of_measure, UNIT_MAPPING, reference.units, label + ".unit_of_measure", errors);
    }
    extraction.lines.push(line);
  });

  return extraction;
}

// ----------------------------
// END: Extraction Validation
// ----------------------------

exports.step = function (input) {
  const sent_request = isPlainObject(input.sent_request) ? input.sent_request : {};
  const llm_contract = isPlainObject(input.llm_contract) ? input.llm_contract : {};
  const reference_contract = isPlainObject(input.reference_contract) ? input.reference_contract : {};
  const attempt = Number.isInteger(sent_request.attempt) ? sent_request.attempt : 0;
  const model = normalizeString(sent_request.model);
  const output = {
    "attempt": attempt,
    "valid": false,
    "stop_reason": "",
    "provider_classification": "",
    "needs_repair": false,
    "repair_request": {},
    "errors": [],
    "extraction": {},
    "lifecycle": { "model": model, "status": "active", "provider_message": "", "fallback_model": normalizeString(input.fallback_model) },
  };

  try {
    // ----------------------------
    // Reference Data
    // ----------------------------
    if (reference_contract.ok !== true) {
      output.stop_reason = "reference_failed";
      output.provider_classification = normalizeString(reference_contract.classification);
      output.errors = ["Destination reference lists are unavailable."];
      return output;
    }
    const reference_body = isPlainObject(reference_contract.body) ? reference_contract.body : {};
    const reference = {
      "units": stringList(reference_body.units),
      "currencies": stringList(reference_body.currencies),
      "sites": stringList(reference_body.sites),
    };

    // ----------------------------
    // Model Lifecycle
    // ----------------------------
    const llm_body = isPlainObject(llm_contract.body) ? llm_contract.body : {};
    const error_code = isPlainObject(llm_body.error) ? normalizeString(llm_body.error.code) : "";
    if (llm_contract.ok !== true) {
      output.provider_classification = normalizeString(llm_contract.classification);
      if (error_code === "model_retired" || error_code === "model_not_found") {
        output.stop_reason = "model_retired";
        output.lifecycle.status = error_code === "model_retired" ? "retired" : "unknown";
        output.lifecycle.provider_message = normalizeString(llm_contract.provider_message);
        output.errors = ["Model " + model + " is not available: " + output.lifecycle.provider_message + " Set llm_model to " + output.lifecycle.fallback_model + " in Config Data."];
      } else {
        output.stop_reason = "provider_failed";
        output.errors = ["The model call failed (" + (output.provider_classification || "unknown") + ")."];
      }
      return output;
    }
    const warnings = Array.isArray(llm_body.warnings) ? llm_body.warnings.filter(isPlainObject) : [];
    const deprecation = warnings.find(function (warning) { return warning.code === "model_deprecated"; });
    if (deprecation !== undefined) {
      output.lifecycle.status = "deprecated";
      output.lifecycle.provider_message = normalizeString(deprecation.message);
    }
    if (llm_body.attempt !== attempt) {
      output.stop_reason = "provider_failed";
      output.errors = ["The model answered a different attempt than the one sent."];
      return output;
    }

    // ----------------------------
    // Validation
    // ----------------------------
    const errors = [];
    const answer = parseAnswer(normalizeString(llm_body.output_text), errors);
    const extraction = answer === null ? null : validateExtraction(answer, normalizeString(input.document_text), reference, errors);

    if (errors.length === 0 && extraction !== null) {
      output.valid = true;
      output.extraction = extraction;
      return output;
    }

    // ----------------------------
    // Repair Decision
    // ----------------------------
    output.stop_reason = "invalid_data";
    output.errors = errors;
    if (attempt < MAX_ATTEMPTS) {
      output.needs_repair = true;
      output.stop_reason = "";
      output.repair_request = Object.assign({}, sent_request, {
        "attempt": attempt + 1,
        "prompt": normalizeString(input.base_prompt) + "\n\n" + REPLAY_MARKER + ":\n"
          + errors.map(function (error_text) { return "- " + error_text; }).join("\n")
          + "\nCopy values exactly from the document and return only the corrected JSON object.",
        "request_key": normalizeString(sent_request.request_key).replace(/:llm:\d+$/, "") + ":llm:" + String(attempt + 1),
      });
    }
    return output;
  } catch {
    output.valid = false;
    output.needs_repair = false;
    output.stop_reason = "provider_failed";
    output.errors = ["Unexpected failure while validating the model answer."];
    return output;
  }
};
