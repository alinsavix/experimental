import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { FIREFOX_EXTENSION_ID, inspectFirefoxConnection } from "../src/preflight.mjs";
import { NATIVE_HOST_NAME } from "../src/paths.mjs";

async function fixture(t) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "firefox-preflight-"));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  const configPath = path.join(directory, "config.json");
  const manifestPath = path.join(directory, `${NATIVE_HOST_NAME}.json`);
  const launcherPath = path.join(directory, "run-native-host.cmd");
  const hostPath = path.join(directory, "native-host.mjs");
  await fs.writeFile(configPath, JSON.stringify({ port: 61234, token: "a".repeat(64) }));
  return {
    directory,
    configPath,
    manifestPath,
    launcherPath,
    hostPath,
    env: {
      ...process.env,
      FIREFOX_TAB_ORGANIZER_DATA_DIR: directory,
      FIREFOX_TAB_ORGANIZER_CONFIG: configPath,
    },
  };
}

test("preflight identifies a missing Windows native-host registration", async (t) => {
  const files = await fixture(t);
  const result = inspectFirefoxConnection({
    platform: "win32",
    env: files.env,
    registryQuery: () => ({ ok: false, key: "test-key", error: "not found" }),
  });

  assert.equal(result.diagnosis.code, "native_host_not_registered");
  assert.equal(result.checks.runtimeConfig.ok, true);
});

test("preflight distinguishes a valid installation from an extension connection", async (t) => {
  const files = await fixture(t);
  await fs.writeFile(files.hostPath, "// test native host\n");
  await fs.writeFile(files.launcherPath, `@echo off\r\n"${process.execPath}" "${files.hostPath}"\r\n`);
  await fs.writeFile(files.manifestPath, JSON.stringify({
    name: NATIVE_HOST_NAME,
    description: "test",
    path: files.launcherPath,
    type: "stdio",
    allowed_extensions: [FIREFOX_EXTENSION_ID],
  }));
  const registryQuery = () => ({ ok: true, key: "test-key", manifestPath: files.manifestPath });

  const disconnected = inspectFirefoxConnection({
    platform: "win32",
    env: files.env,
    registryQuery,
  });
  assert.equal(disconnected.diagnosis.code, "firefox_not_connected");

  const connected = inspectFirefoxConnection({
    connected: true,
    platform: "win32",
    env: files.env,
    registryQuery,
  });
  assert.equal(connected.diagnosis.code, "ready");
});

test("preflight reports a manifest whose launcher is missing", async (t) => {
  const files = await fixture(t);
  await fs.writeFile(files.manifestPath, JSON.stringify({
    name: NATIVE_HOST_NAME,
    description: "test",
    path: files.launcherPath,
    type: "stdio",
    allowed_extensions: [FIREFOX_EXTENSION_ID],
  }));

  const result = inspectFirefoxConnection({
    platform: "win32",
    env: files.env,
    registryQuery: () => ({ ok: true, key: "test-key", manifestPath: files.manifestPath }),
  });
  assert.equal(result.diagnosis.code, "native_launcher_missing");
});

test("preflight reports a launcher that points to a stale native-host path", async (t) => {
  const files = await fixture(t);
  await fs.writeFile(files.launcherPath, `@echo off\r\n"${process.execPath}" "${files.hostPath}"\r\n`);
  await fs.writeFile(files.manifestPath, JSON.stringify({
    name: NATIVE_HOST_NAME,
    description: "test",
    path: files.launcherPath,
    type: "stdio",
    allowed_extensions: [FIREFOX_EXTENSION_ID],
  }));

  const result = inspectFirefoxConnection({
    platform: "win32",
    env: files.env,
    registryQuery: () => ({ ok: true, key: "test-key", manifestPath: files.manifestPath }),
  });
  assert.equal(result.diagnosis.code, "native_launcher_missing");
  assert.equal(result.checks.nativeLauncher.hostExists, false);
});
