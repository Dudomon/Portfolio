"use strict";
/*
 * Project Config Data keys. Secrets and workspace-specific URLs are blank
 * in every committed export; fill them in Tray after creating the canvases.
 * Environments (demo / test / prod) differ only in these values.
 * The README key table mirrors this list (a test keeps them in sync).
 */

const CONFIG_KEYS = [
  { "key": "acme_environment", "default": "demo", "secret": false, "purpose": "Environment this project belongs to (demo, test or prod). The shared HTTP hop sends it; the mock provider refuses requests from another environment.", "read_by": ["Mock Provider API", "Shared - HTTP Request With Retry"] },
  { "key": "mock_provider_webhook_url", "default": "", "secret": false, "purpose": "Webhook URL of the Mock Provider API workflow (copy it from that trigger). The only outbound URL in the project.", "read_by": ["Shared - HTTP Request With Retry"] },
  { "key": "mock_provider_csrf_token", "default": "", "secret": true, "purpose": "Protects the mock provider webhook; sent as x-csrf-token.", "read_by": ["Mock Provider API (trigger)", "Shared - HTTP Request With Retry"] },
  { "key": "intake_csrf_token", "default": "", "secret": true, "purpose": "Protects the intake webhook at the Tray platform level (x-csrf-token).", "read_by": ["Intake - Webhook Listener (trigger)"] },
  { "key": "intake_shared_secret", "default": "", "secret": true, "purpose": "Application-level secret the sender puts in x-acme-intake-secret; checked inside the workflow (401 on mismatch, 503 when blank).", "read_by": ["Intake - Webhook Listener"] },
  { "key": "replay_csrf_token", "default": "", "secret": true, "purpose": "Protects the operator replay webhook (x-csrf-token).", "read_by": ["Queue - Replay Unit (trigger)"] },
  { "key": "mock_client_id", "default": "acme-supply-demo", "secret": false, "purpose": "Client identifier sent to the mock login (not a credential).", "read_by": ["Auth - Token Lifecycle"] },
  { "key": "token_refresh_margin_seconds", "default": "300", "secret": false, "purpose": "Safety margin subtracted from the token expiry; the hop stops using the token this early.", "read_by": ["Auth - Token Lifecycle"] },
  { "key": "http_max_attempts", "default": "3", "secret": false, "purpose": "Attempts per request in the shared HTTP hop (first try included), 1-5.", "read_by": ["Shared - HTTP Request With Retry"] },
  { "key": "http_retry_delay_seconds", "default": "2", "secret": false, "purpose": "Fixed wait between retries in the shared HTTP hop, 1-30 seconds.", "read_by": ["Shared - HTTP Request With Retry"] },
  { "key": "mock_delay_seconds", "default": "30", "secret": false, "purpose": "How long the mock waits for the \"delay\" fault; above the hop's 20 s timeout so the caller sees a timeout.", "read_by": ["Mock Provider API"] },
  { "key": "llm_model", "default": "acme-extract-v2", "secret": false, "purpose": "Model used for extraction. Changing model is a config change only.", "read_by": ["Extraction - LLM With Validation And Replay"] },
  { "key": "llm_fallback_model", "default": "acme-extract-v2", "secret": false, "purpose": "Model named in the alert when llm_model is retired; an operator copies it into llm_model.", "read_by": ["Extraction - LLM With Validation And Replay"] },
  { "key": "queue_lease_minutes", "default": "30", "secret": false, "purpose": "How long a supervisor run holds the queue lease (1-240).", "read_by": ["Queue - Supervisor"] },
  { "key": "queue_claim_stale_minutes", "default": "60", "secret": false, "purpose": "Age after which an in_progress claim counts as crashed and may be replayed.", "read_by": ["Queue - Replay Unit"] },
];

function projectConfig() {
  const config = {};
  for (const entry of CONFIG_KEYS) config[entry.key] = entry.default;
  return config;
}

module.exports = { CONFIG_KEYS, projectConfig };
