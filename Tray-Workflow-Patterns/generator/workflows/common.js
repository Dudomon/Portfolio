"use strict";

const L = require("../lib");
const { jp, str, bool, obj } = L;

const LINKS = {
  "MOCK_PROVIDER": L.trayLink("MOCK_PROVIDER"),
  "AUTH": L.trayLink("AUTH_TOKEN_LIFECYCLE"),
  "INTAKE": L.trayLink("INTAKE"),
  "EXTRACTION": L.trayLink("EXTRACTION"),
  "OPS": L.trayLink("OPS_ERROR_HANDLER"),
  "SHARED_HTTP": L.trayLink("SHARED_HTTP"),
  "SUPERVISOR": L.trayLink("QUEUE_SUPERVISOR"),
  "REPLAY": L.trayLink("QUEUE_REPLAY"),
  "ORDERS": L.trayLink("ORDERS"),
};

const TITLES = {
  "MOCK_PROVIDER": "[DEMO] Mock Provider API",
  "AUTH_TOKEN_LIFECYCLE": "[DEMO] Auth - Token Lifecycle",
  "INTAKE": "[DEMO] Intake - Webhook Listener",
  "EXTRACTION": "[DEMO] Extraction - LLM With Validation And Replay",
  "OPS_ERROR_HANDLER": "[DEMO] Ops - Error Handler And Alert",
  "SHARED_HTTP": "[DEMO] Shared - HTTP Request With Retry",
  "QUEUE_SUPERVISOR": "[DEMO] Queue - Supervisor",
  "QUEUE_REPLAY": "[DEMO] Queue - Replay Unit",
  "ORDERS": "[DEMO] Orders - Create With Reconciliation",
};

const KEYS = {
  "TOKEN_RECORD": "acme_mock_access_token",
  "MOCK_STATE": "acme_mock_provider_state",
  "QUEUE_INDEX": "acme_queue_index",
  "QUEUE_LEASE": "acme_queue_supervisor_lease",
  "ERROR_LOG": "acme_ops_error_log",
  "ERROR_LOG_FALLBACK": "acme_ops_error_log_fallback",
};

function unitKey(unit_id_path) {
  return "acme_queue_unit_{" + unit_id_path + "}";
}

// Every outbound call goes through the shared HTTP hop.
function callHop(title, operation, body, options) {
  return L.callWorkflow(
    title,
    "Calls " + operation + " through the shared HTTP hop (retry, classification, single failure record): " + LINKS.SHARED_HTTP,
    "SHARED_HTTP",
    obj({
      "operation": str(operation),
      "body": body,
      "idempotent": bool(options.idempotent),
      "requires_token": bool(options.requires_token),
      "context": obj({
        "source_workflow": jp("$.env.workflow_title"),
        "business_reference": options.business_reference,
        "correlation_id": options.correlation_id,
        "execution_log_url": jp("$.env.execution_log_url"),
      }),
    })
  );
}

function reportToOps(title, error_path) {
  return L.callWorkflow(
    title,
    "Hands the error contract to the single Ops record builder: " + LINKS.OPS,
    "OPS_ERROR_HANDLER",
    obj({
      "error": error_path,
      "caller_execution_log_url": jp("$.env.execution_log_url"),
    })
  );
}

module.exports = { L, LINKS, TITLES, KEYS, unitKey, callHop, reportToOps };
