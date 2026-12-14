import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import test from "node:test";

const script = await fs.readFile(new URL("../scripts/sign-extension.mjs", import.meta.url), "utf8");

test("signing uses the unlisted channel and only the current submission's XPI", async (t) => {
  const root = await createSigningFixture(t, `
    const args = process.argv.slice(2);
    const value = (flag) => args[args.indexOf(flag) + 1];
    if (value("--channel") !== "unlisted") process.exit(3);
    if (value("--source-dir") !== path.join(process.cwd(), "extension")) process.exit(4);
    if (value("--amo-metadata") !== path.join(process.cwd(), "amo-metadata.json")) process.exit(5);
    if (process.env.WEB_EXT_API_KEY !== "test-key") process.exit(6);
    if (process.env.WEB_EXT_API_SECRET !== "test-secret") process.exit(7);
    fs.writeFileSync(path.join(value("--artifacts-dir"), "current.xpi"), "fixture");
  `);
  const oldArtifact = path.join(root, "artifacts", "amo", "old.xpi");
  await fs.mkdir(path.dirname(oldArtifact), { recursive: true });
  await fs.writeFile(oldArtifact, "old fixture");
  const result = runSigning(root);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /Signed XPI: .*submission-.*current\.xpi/);
  assert.doesNotMatch(result.stdout, /old\.xpi/);
});

test("signing failure cannot fall back to an old artifact", async (t) => {
  const root = await createSigningFixture(t, "process.exit(9);");
  const result = runSigning(root);
  assert.equal(result.status, 9);
  assert.doesNotMatch(result.stdout, /Signed XPI:/);
});

test("a successful tool exit without a signed XPI is reported as failure", async (t) => {
  const root = await createSigningFixture(t, "");
  const result = runSigning(root);
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /Expected one signed XPI/);
  assert.doesNotMatch(result.stdout, /Signed XPI:/);
});

function runSigning(root) {
  return spawnSync(process.execPath, [path.join(root, "scripts", "sign-extension.mjs")], {
    cwd: root,
    encoding: "utf8",
    timeout: 10000,
    env: {
      ...process.env,
      AMO_CHANNEL: "unlisted",
      AMO_API_KEY: "test-key",
      AMO_API_SECRET: "test-secret",
    },
  });
}

async function createSigningFixture(t, body) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), "youtube-slower-downer-test-"));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const scriptsDir = path.join(root, "scripts");
  const toolDir = path.join(root, "node_modules", "web-ext", "bin");
  await fs.mkdir(scriptsDir, { recursive: true });
  await fs.mkdir(toolDir, { recursive: true });
  await fs.writeFile(path.join(scriptsDir, "sign-extension.mjs"), script);
  await fs.writeFile(path.join(toolDir, "web-ext.js"), `
    const fs = require("node:fs");
    const path = require("node:path");
    ${body}
  `);
  return root;
}
