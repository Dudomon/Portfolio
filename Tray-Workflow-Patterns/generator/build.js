#!/usr/bin/env node
"use strict";
/*
 * Generates exports/*.json from generator/workflows and scripts/.
 *
 *   node generator/build.js            write exports/
 *   node generator/build.js --check    fail if exports/ differs from a fresh build
 *   node generator/build.js --live-ids live-ids.json --out dist
 *                                      write import-ready copies with every
 *                                      PLACEHOLDER_* replaced (see README)
 */

const fs = require("node:fs");
const path = require("node:path");
const { ROOT, buildExport } = require("./lib");
const { projectConfig } = require("./config");
const definitions = require("./workflows");
const { TITLES } = require("./workflows/common");

function render(definition) {
  return JSON.stringify(buildExport(definition, projectConfig(), TITLES), null, 2) + "\n";
}

function buildAll() {
  return definitions.map((definition) => ({ "file": definition.file, "text": render(definition) }));
}

function applyLiveIds(text, live_ids) {
  let filled = text;
  for (const [placeholder, value] of Object.entries(live_ids)) {
    if (!/^PLACEHOLDER_[A-Z0-9_]+$/.test(placeholder)) {
      throw new Error("live-ids keys must be PLACEHOLDER_* names: " + placeholder);
    }
    filled = filled.split(placeholder).join(value);
  }
  const remaining = filled.match(/PLACEHOLDER_[A-Z0-9_]+/g);
  if (remaining) {
    throw new Error("Unfilled placeholders: " + Array.from(new Set(remaining)).join(", "));
  }
  return filled;
}

function main(argv) {
  const exports_dir = path.join(ROOT, "exports");
  const built = buildAll();

  if (argv.includes("--check")) {
    const problems = [];
    const expected_files = new Set(built.map((item) => item.file));
    for (const item of built) {
      const target = path.join(exports_dir, item.file);
      if (!fs.existsSync(target)) problems.push("missing " + item.file);
      else if (fs.readFileSync(target, "utf8") !== item.text) problems.push("stale " + item.file);
    }
    for (const existing of fs.readdirSync(exports_dir)) {
      if (existing.endsWith(".json") && !expected_files.has(existing)) problems.push("unexpected " + existing);
    }
    if (problems.length > 0) {
      console.error("FAIL exports are not in sync with the generator:\n  " + problems.join("\n  "));
      return 1;
    }
    console.log("OK " + built.length + " exports match the generator");
    return 0;
  }

  const live_index = argv.indexOf("--live-ids");
  if (live_index !== -1) {
    const live_ids = JSON.parse(fs.readFileSync(argv[live_index + 1], "utf8"));
    const out_index = argv.indexOf("--out");
    const out_dir = path.resolve(out_index !== -1 ? argv[out_index + 1] : "dist");
    fs.mkdirSync(out_dir, { recursive: true });
    for (const item of built) {
      fs.writeFileSync(path.join(out_dir, item.file), applyLiveIds(item.text, live_ids));
    }
    console.log("Wrote " + built.length + " filled exports to " + out_dir);
    return 0;
  }

  fs.mkdirSync(exports_dir, { recursive: true });
  for (const item of built) fs.writeFileSync(path.join(exports_dir, item.file), item.text);
  console.log("Wrote " + built.length + " exports to " + exports_dir);
  return 0;
}

module.exports = { buildAll, applyLiveIds };

if (require.main === module) process.exitCode = main(process.argv.slice(2));
