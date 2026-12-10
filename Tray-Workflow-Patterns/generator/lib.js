"use strict";
/*
 * Small builders for Tray workflow export JSON. Every property uses Tray's
 * typed wrapper ({ "type": ..., "value": ... }). The workflow modules under
 * generator/workflows/ are the editable source; exports/ is generated.
 */

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const ROOT = path.resolve(__dirname, "..");

// Connector versions. HTTP Client 5.8 is the documented baseline; the
// rest are the versions seen in current real exports. Confirm each one is
// still the newest in the live builder before importing.
const VERSIONS = {
  "webhook": "2.3",
  "trigger-reply": "1.1",
  "scheduled": "3.5",
  "noop": "1.1",
  "callable-trigger": "2.0",
  "callable-workflow-response": "1.0",
  "call-workflow": "2.0",
  "http-client": "5.8",
  "script": "3.4",
  "storage": "1.6",
  "boolean-condition": "2.3",
  "branch": "1.3",
  "loop": "1.3",
  "break-loop": "1.1",
  "delay": "1.0",
};

// ----------------------------
// Placeholders: values only a live workspace can provide.
// ----------------------------

const WORKSPACE_PLACEHOLDER = "PLACEHOLDER_WORKSPACE_ID";
const PROJECT_PLACEHOLDER = "PLACEHOLDER_PROJECT_ID";

function workflowIdPlaceholder(slug_upper) {
  return "PLACEHOLDER_WORKFLOW_ID__" + slug_upper;
}

function trayLink(slug_upper) {
  return "https://app.tray.io/workspaces/" + WORKSPACE_PLACEHOLDER
    + "/projects/" + PROJECT_PLACEHOLDER
    + "/workflows/" + workflowIdPlaceholder(slug_upper) + "/edit";
}

// ----------------------------
// Typed values
// ----------------------------

const str = (value) => ({ "type": "string", "value": value });
const int = (value) => ({ "type": "integer", "value": value });
const bool = (value) => ({ "type": "boolean", "value": value });
const nul = () => ({ "type": "null", "value": null });
const arr = (items) => ({ "type": "array", "value": items });
const obj = (fields) => ({ "type": "object", "value": fields });
function jp(json_path, fallback) {
  const wrapped = { "type": "jsonpath", "value": json_path };
  if (fallback !== undefined) wrapped.fallback = fallback;
  return wrapped;
}

// ----------------------------
// Steps
// ----------------------------

function step(connector_name, operation, title, properties, extra) {
  const built = {
    "title": title,
    "connector": { "name": connector_name, "version": VERSIONS[connector_name] },
    "operation": operation,
    "output_schema": {},
    "error_handling": {},
    "properties": properties,
  };
  if (extra && extra.description) built.description = extra.description;
  if (extra && extra.error_handling) built.error_handling = extra.error_handling;
  return built;
}

function readScript(relative_file) {
  return fs.readFileSync(path.join(ROOT, "scripts", relative_file), "utf8");
}

function script(title, description, relative_file, variables) {
  return step("script", "execute", title, {
    "variables": arr(variables.map(([name, value]) => obj({ "name": str(name), "value": value }))),
    "script": str(readScript(relative_file)),
    "file_output": bool(false),
  }, { description });
}

function header(key, value) {
  return obj({ "key": str(key), "value": str(value) });
}

function httpPost(title, description, options) {
  return step("http-client", "post_request", title, {
    "url": options.url,
    "auth": obj({ "none": nul() }),
    "follow_redirect": bool(false),
    "follow_keep_method": bool(false),
    "reject_unauthorized": bool(true),
    "follow_authorization_header": bool(false),
    "parse_response": str("true"),
    "include_raw_body": bool(false),
    "status_code": obj({ "range": obj({ "from": int(100), "to": int(599) }) }),
    "case_sensitive_headers": bool(false),
    "headers": arr(options.headers.map(([key, value]) => header(key, value))),
    "body": obj({ "raw": options.body }),
    "timeout": int(options.timeout_ms),
  }, { description, error_handling: options.error_handling });
}

function webhookTrigger(title, token_config_key) {
  return step("webhook", "webhook_with_response", title, {
    "allow_cors": bool(false),
    "token": jp("$.config." + token_config_key),
  });
}

function triggerReply(title, status_path, body_path) {
  return step("trigger-reply", "trigger-reply", title, {
    "status": status_path,
    "body": body_path,
  });
}

function scheduledSimple(title, interval, time_unit) {
  return step("scheduled", "simple", title, {
    "synchronous": bool(false),
    "public_url": jp("$.env.public_url"),
    "interval": int(interval),
    "time_unit": str(time_unit),
  });
}

function manualTrigger(title) {
  return step("noop", "trigger", title, {});
}

function callableTrigger(title) {
  return step("callable-trigger", "trigger_and_respond", title, {});
}

function callableResponse(title, response) {
  return step("callable-workflow-response", "response", title, { "response": response });
}

function callWorkflow(title, description, target_slug_upper, trigger_input, error_handling) {
  return step("call-workflow", "fire_and_wait_for_response", title, {
    "workflow_id": str(workflowIdPlaceholder(target_slug_upper)),
    "trigger_input": trigger_input,
  }, { description, error_handling });
}

function storage(operation, title, description, scope, key, extra_properties, error_handling) {
  return step("storage", operation, title, Object.assign({
    "scope": str(scope),
    "key": str(key),
  }, extra_properties || {}), { description, error_handling });
}

function booleanCondition(title, conditions, strictness) {
  return step("boolean-condition", "boolean_condition", title, {
    "conditions": arr(conditions.map(([json_path, value2]) => obj({
      "value1": json_path,
      "comparison_type": str("==="),
      "value2": typeof value2 === "boolean" ? bool(value2) : str(value2),
    }))),
    "strictness": str(strictness || "All"),
  });
}

function branchStep(title, value_path, branches) {
  return step("branch", "simple", title, {
    "value": value_path,
    "branches": arr(branches.map(([value, label]) => obj({ "value": str(value), "label": str(label) }))),
  });
}

function loopForever(title) {
  return step("loop", "loop_forever", title, {});
}

function loopArray(title, array_path) {
  return step("loop", "loop_array", title, { "array": array_path });
}

function breakLoop(title) {
  return step("break-loop", "break", title, {});
}

function delay(title, description, seconds_value) {
  return step("delay", "delay", title, {
    "time_unit": str("seconds"),
    "delay_value": seconds_value,
  }, { description });
}

// ----------------------------
// Structure nodes
// ----------------------------

const N = (name) => ({ "name": name, "type": "normal", "content": {} });
const IF = (name, when_true, when_false) => ({
  "name": name, "type": "branch", "content": { "true": when_true, "false": when_false },
});
const BRANCH = (name, contents) => ({ "name": name, "type": "branch", "content": contents });
const MANUAL = (name, on_success, on_error) => ({
  "name": name, "type": "branch", "content": { "success": on_success, "error": on_error },
});
const LOOP = (name, body) => ({ "name": name, "type": "loop", "content": { "_loop": body } });
const BREAK = (name, target) => ({ "name": name, "type": "break", "content": {}, "target": target });

// ----------------------------
// Export envelope
// ----------------------------

function deterministicUuid(seed) {
  const hex = crypto.createHash("sha256").update(seed).digest("hex");
  // RFC 4122 layout, version nibble 5-style, variant 8-b.
  return [
    hex.slice(0, 8),
    hex.slice(8, 12),
    "5" + hex.slice(13, 16),
    ((parseInt(hex.slice(16, 18), 16) & 0x3f) | 0x80).toString(16) + hex.slice(18, 20),
    hex.slice(20, 32),
  ].join("-");
}

function buildExport(definition, project_config, title_by_key) {
  const workflow = {
    "id": deterministicUuid("acme-supply-demo/workflow/" + definition.slug),
    "created": "2026-12-09T00:00:00.000000Z",
    "workspace_id": WORKSPACE_PLACEHOLDER,
    "project_id": PROJECT_PLACEHOLDER,
    "group": deterministicUuid("acme-supply-demo/group/" + definition.slug),
    "creator": "PLACEHOLDER_CREATOR_ID",
    "version": { "id": "", "created": "2026-12-09T00:00:00.000000Z" },
    "title": definition.title,
    "description": definition.description,
    "enabled": false,
    "tags": ["acme-supply-demo"],
    "settings": {
      "config": project_config,
      "input_schema": {},
      "output_schema": {},
    },
    "steps_structure": definition.structure,
    "steps": definition.steps,
    "legacy_error_handling": false,
    "dependencies": (definition.dependencies || []).map((target_slug_upper) => ({
      "id": workflowIdPlaceholder(target_slug_upper),
      "name": (title_by_key || {})[target_slug_upper] || target_slug_upper,
    })),
  };
  // The version id is derived from the behavior, so any change produces a
  // fresh id and an unchanged workflow regenerates byte-identically.
  const content_hash_seed = JSON.stringify(Object.assign({}, workflow, { "version": null }));
  workflow.version.id = deterministicUuid("acme-supply-demo/version/" + content_hash_seed);

  return {
    "tray_export_version": 4,
    "export_type": "workflow",
    "workflows": [workflow],
    "projects": [],
    "data_tables": [],
    "vector_tables": [],
    "agents": [],
    "apim_operations": [],
  };
}

module.exports = {
  ROOT, VERSIONS, trayLink, workflowIdPlaceholder,
  str, int, bool, nul, arr, obj, jp,
  script, httpPost, webhookTrigger, triggerReply, scheduledSimple, manualTrigger,
  callableTrigger, callableResponse, callWorkflow, storage, booleanCondition,
  branchStep, loopForever, loopArray, breakLoop, delay,
  N, IF, BRANCH, MANUAL, LOOP, BREAK,
  buildExport,
};
