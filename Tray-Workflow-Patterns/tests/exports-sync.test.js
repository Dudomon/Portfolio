"use strict";
/*
 * Proves the exports are generated, that every embedded script body is
 * byte-identical to its scripts/*.js file, and checks a few topology rules
 * the project follows (no script directly after script, placeholders only
 * where a live ID is required, Config Data keys match the README).
 */

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { buildAll, applyLiveIds } = require("../generator/build");
const { CONFIG_KEYS } = require("../generator/config");

const ROOT = path.join(__dirname, "..");
const EXPORTS_DIR = path.join(ROOT, "exports");
const SCRIPTS_DIR = path.join(ROOT, "scripts");

function loadExports() {
  return fs.readdirSync(EXPORTS_DIR).filter((name) => name.endsWith(".json")).sort().map((name) => ({
    name,
    "document": JSON.parse(fs.readFileSync(path.join(EXPORTS_DIR, name), "utf8")),
  }));
}

function listScriptFiles(directory) {
  const found = [];
  for (const entry of fs.readdirSync(directory, { "withFileTypes": true })) {
    const full = path.join(directory, entry.name);
    if (entry.isDirectory()) found.push(...listScriptFiles(full));
    else if (entry.name.endsWith(".js")) found.push(full);
  }
  return found;
}

function walkStructure(nodes, visit, parent_list) {
  nodes.forEach((node, index) => {
    visit(node, nodes, index);
    for (const child of Object.values(node.content || {})) {
      if (Array.isArray(child)) walkStructure(child, visit, child);
    }
  });
}

test("exports on disk equal a fresh generator run (deterministic regeneration)", () => {
  const first = buildAll();
  const second = buildAll();
  assert.deepEqual(first, second, "two generator runs differ");
  for (const item of first) {
    const on_disk = fs.readFileSync(path.join(EXPORTS_DIR, item.file), "utf8");
    assert.equal(on_disk, item.text, item.file + " is stale; run node generator/build.js");
  }
  assert.equal(loadExports().length, first.length, "unexpected extra export files");
});

test("every embedded script body is identical to a scripts/*.js file, and every file is used", () => {
  const file_texts = new Map(listScriptFiles(SCRIPTS_DIR).map((file) => [fs.readFileSync(file, "utf8"), path.relative(SCRIPTS_DIR, file)]));
  const used = new Set();
  let embedded_count = 0;
  for (const { name, document } of loadExports()) {
    for (const [step_name, step] of Object.entries(document.workflows[0].steps)) {
      if (step.connector.name !== "script") continue;
      embedded_count += 1;
      const body = step.properties.script.value;
      assert.ok(file_texts.has(body), name + " " + step_name + " has no identical scripts/*.js file");
      used.add(file_texts.get(body));
    }
  }
  assert.ok(embedded_count >= 20);
  for (const relative of file_texts.values()) assert.ok(used.has(relative), relative + " is not embedded in any export");
});

// The steps that can run immediately before whatever follows `node`:
// the node itself, or for a branch/loop the last step of each arm (an
// empty arm means the branch step itself is the predecessor).
function exitSteps(node) {
  const arms = Object.values(node.content || {}).filter(Array.isArray);
  if (arms.length === 0 || node.type === "loop") return [node.name];
  const exits = [];
  for (const arm of arms) {
    if (arm.length === 0) exits.push(node.name);
    else exits.push(...exitSteps(arm[arm.length - 1]));
  }
  return exits;
}

test("no script step directly follows another script step on the same path", () => {
  for (const { name, document } of loadExports()) {
    const steps = document.workflows[0].steps;
    walkStructure(document.workflows[0].steps_structure, (node, siblings, index) => {
      if (index === 0 || steps[node.name].connector.name !== "script") return;
      for (const previous_name of exitSteps(siblings[index - 1])) {
        assert.notEqual(steps[previous_name].connector.name, "script", name + ": " + previous_name + " -> " + node.name);
      }
    });
  }
});

test("every export has a UUID version id, blank secrets, and only known placeholders", () => {
  const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  const secret_keys = CONFIG_KEYS.filter((entry) => entry.secret).map((entry) => entry.key);
  for (const { name, document } of loadExports()) {
    const workflow = document.workflows[0];
    assert.match(workflow.version.id, uuid, name);
    assert.equal(document.export_type, "workflow");
    for (const key of secret_keys) assert.equal(workflow.settings.config[key], "", name + " " + key);
    const placeholders = JSON.stringify(document).match(/PLACEHOLDER_[A-Z0-9_]+/g) || [];
    for (const placeholder of placeholders) {
      assert.match(placeholder, /^PLACEHOLDER_(WORKSPACE_ID|PROJECT_ID|CREATOR_ID|WORKFLOW_ID__[A-Z_]+)$/, name);
    }
  }
});

test("call-workflow targets and dependencies use the same placeholders", () => {
  for (const { name, document } of loadExports()) {
    const workflow = document.workflows[0];
    const targets = new Set(Object.values(workflow.steps)
      .filter((step) => step.connector.name === "call-workflow")
      .map((step) => step.properties.workflow_id.value));
    const dependencies = new Set(workflow.dependencies.map((dependency) => dependency.id));
    assert.deepEqual([...targets].sort(), [...dependencies].sort(), name);
  }
});

test("--live-ids fills every placeholder and refuses partial maps", () => {
  const item = buildAll()[0];
  assert.throws(() => applyLiveIds(item.text, {}), /Unfilled placeholders/);
  const ids = {};
  for (const placeholder of new Set(item.text.match(/PLACEHOLDER_[A-Z0-9_]+/g))) ids[placeholder] = "filled-" + placeholder.length;
  assert.ok(!applyLiveIds(item.text, ids).includes("PLACEHOLDER_"));
});

test("README Config Data table lists exactly the generator's keys", () => {
  const readme = fs.readFileSync(path.join(ROOT, "README.md"), "utf8");
  const section = readme.split("## Config Data")[1].split("\n## ")[0];
  const listed = [...section.matchAll(/^\| `([a-z_]+)` \|/gm)].map((match) => match[1]).sort();
  assert.deepEqual(listed, CONFIG_KEYS.map((entry) => entry.key).sort());
});
