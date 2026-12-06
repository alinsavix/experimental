import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { NATIVE_HOST_NAME } from "../src/paths.mjs";
import {
  ensureRuntimeConfig,
  projectRoot,
  resolveNativeHostPath,
  writeNativeHostFiles,
} from "../scripts/native-host-files.mjs";

test("source-tree installer resolves the source native host when root dist is absent", () => {
  assert.equal(resolveNativeHostPath(), path.join(projectRoot, "native-host", "host.mjs"));
});

test("installer helpers generate an authenticated runtime and matching native manifest", async (t) => {
  const directory = await fsp.mkdtemp(path.join(os.tmpdir(), "firefox-native-install-"));
  t.after(() => fsp.rm(directory, { recursive: true, force: true }));

  const previousData = process.env.FIREFOX_TAB_ORGANIZER_DATA_DIR;
  const previousConfig = process.env.FIREFOX_TAB_ORGANIZER_CONFIG;
  process.env.FIREFOX_TAB_ORGANIZER_DATA_DIR = directory;
  process.env.FIREFOX_TAB_ORGANIZER_CONFIG = path.join(directory, "config.json");
  t.after(() => {
    if (previousData === undefined) delete process.env.FIREFOX_TAB_ORGANIZER_DATA_DIR;
    else process.env.FIREFOX_TAB_ORGANIZER_DATA_DIR = previousData;
    if (previousConfig === undefined) delete process.env.FIREFOX_TAB_ORGANIZER_CONFIG;
    else process.env.FIREFOX_TAB_ORGANIZER_CONFIG = previousConfig;
  });

  const configPath = ensureRuntimeConfig({ force: true });
  const runtime = JSON.parse(fs.readFileSync(configPath, "utf8"));
  assert.ok(Number.isInteger(runtime.port));
  assert.match(runtime.token, /^[a-f0-9]{64}$/);

  const files = writeNativeHostFiles();
  const manifest = JSON.parse(fs.readFileSync(files.manifestPath, "utf8"));
  assert.equal(manifest.name, NATIVE_HOST_NAME);
  assert.equal(manifest.path, files.launcherPath);
  assert.deepEqual(manifest.allowed_extensions, ["tab-organizer-bridge@firefox.lupine.org"]);
  assert.ok(fs.existsSync(files.launcherPath));
});
