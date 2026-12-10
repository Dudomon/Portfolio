#!/usr/bin/env node
"use strict";
/*
 * Sends one webhook fixture to the deployed intake workflow.
 * Values come from environment variables, never from the repository:
 *   INTAKE_WEBHOOK_URL     the intake trigger URL
 *   INTAKE_CSRF_TOKEN      Config Data intake_csrf_token
 *   INTAKE_SHARED_SECRET   Config Data intake_shared_secret
 *
 *   node tools/send-fixture.js fixtures/webhook/valid-email-received.json
 *
 * The fixture's auth_case decides the shared-secret header: valid_secret,
 * wrong_secret or missing_secret. Requires Node 20+ (global fetch).
 */

const fs = require("node:fs");

async function main() {
  const fixture_path = process.argv[2];
  if (!fixture_path) throw new Error("usage: node tools/send-fixture.js <fixture.json>");
  const fixture = JSON.parse(fs.readFileSync(fixture_path, "utf8"));
  const url = process.env.INTAKE_WEBHOOK_URL;
  if (!url) throw new Error("INTAKE_WEBHOOK_URL is not set");

  const headers = Object.assign({ "content-type": "application/json", "x-csrf-token": process.env.INTAKE_CSRF_TOKEN || "" }, fixture.headers || {});
  const shared_value = process.env.INTAKE_SHARED_SECRET || "";
  if (fixture.auth_case === "valid_secret") headers["x-acme-intake-secret"] = shared_value;
  if (fixture.auth_case === "wrong_secret") headers["x-acme-intake-secret"] = "wrong-" + shared_value;

  const response = await fetch(url, { "method": "POST", headers, "body": JSON.stringify(fixture.body) });
  const text = await response.text();
  console.log("HTTP " + response.status + " (expected " + fixture.expected.http_status + ")");
  console.log(text);
  process.exitCode = response.status === fixture.expected.http_status ? 0 : 1;
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 2;
});
