// scripts/install-native-host.mjs
import { spawnSync } from "node:child_process";

// src/paths.mjs
import os from "node:os";
import path from "node:path";
var NATIVE_HOST_NAME = "org.lupine.firefox_tab_organizer_bridge";
var LEGACY_NATIVE_HOST_NAME = "com.openai.firefox_tab_organizer";
function userDataDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (env.FIREFOX_TAB_ORGANIZER_DATA_DIR) return path.resolve(env.FIREFOX_TAB_ORGANIZER_DATA_DIR);
  if (platform === "win32") {
    return path.join(env.LOCALAPPDATA || path.join(home, "AppData", "Local"), "Lupine", "FirefoxTabOrganizer");
  }
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Lupine", "FirefoxTabOrganizer");
  }
  return path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "lupine", "firefox-tab-organizer");
}
function runtimeConfigPath(options = {}) {
  const env = options.env ?? process.env;
  return path.resolve(env.FIREFOX_TAB_ORGANIZER_CONFIG || path.join(userDataDirectory(options), "config.json"));
}
function snapshotDirectory(options = {}) {
  const env = options.env ?? process.env;
  return path.resolve(env.FIREFOX_TAB_ORGANIZER_SNAPSHOT_DIR || path.join(userDataDirectory(options), "snapshots"));
}
function nativeManifestDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (platform === "win32") return userDataDirectory({ platform, env, home });
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Mozilla", "NativeMessagingHosts");
  }
  return path.join(home, ".mozilla", "native-messaging-hosts");
}

// scripts/native-host-files.mjs
import fs from "node:fs";
import path2 from "node:path";
import { randomBytes, randomInt } from "node:crypto";
import { fileURLToPath } from "node:url";
var projectRoot = path2.resolve(path2.dirname(fileURLToPath(import.meta.url)), "..");
function shellQuote(value) {
  return `'${String(value).replaceAll("'", `'\\''`)}'`;
}
function ensureRuntimeConfig({ force = false } = {}) {
  const configPath = runtimeConfigPath();
  fs.mkdirSync(path2.dirname(configPath), { recursive: true });
  if (!fs.existsSync(configPath) || force) {
    const legacyPath = path2.join(projectRoot, "runtime", "config.json");
    if (!force && fs.existsSync(legacyPath)) {
      fs.copyFileSync(legacyPath, configPath);
    } else {
      fs.writeFileSync(
        configPath,
        `${JSON.stringify({ port: randomInt(49152, 65535), token: randomBytes(32).toString("hex") }, null, 2)}
`,
        { mode: 384 }
      );
    }
  }
  if (process.platform !== "win32") fs.chmodSync(configPath, 384);
  return configPath;
}
function migrateLegacySnapshots() {
  const legacyDirectory = path2.join(projectRoot, "data", "snapshots");
  const destination = snapshotDirectory();
  if (!fs.existsSync(legacyDirectory)) return destination;
  fs.mkdirSync(destination, { recursive: true });
  fs.cpSync(legacyDirectory, destination, { recursive: true, force: false, errorOnExist: false });
  return destination;
}
function resolveNativeHostPath(root = projectRoot) {
  const packagedHostPath = path2.join(root, "dist", "native-host.mjs");
  if (fs.existsSync(packagedHostPath)) return packagedHostPath;
  const sourceHostPath = path2.join(root, "native-host", "host.mjs");
  if (fs.existsSync(sourceHostPath)) return sourceHostPath;
  throw new Error(`Cannot find a native host under ${root}`);
}
function writeNativeHostFiles({ platform = process.platform } = {}) {
  const dataDir = userDataDirectory({ platform });
  const manifestDir = nativeManifestDirectory({ platform });
  const configPath = runtimeConfigPath({ platform });
  const hostPath = resolveNativeHostPath();
  const manifestPath = path2.join(manifestDir, `${NATIVE_HOST_NAME}.json`);
  const legacyManifestPath = path2.join(manifestDir, `${LEGACY_NATIVE_HOST_NAME}.json`);
  const launcherPath = path2.join(dataDir, platform === "win32" ? "run-native-host.cmd" : "run-native-host.sh");
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(manifestDir, { recursive: true });
  if (platform === "win32") {
    fs.writeFileSync(
      launcherPath,
      `@echo off\r
set "FIREFOX_TAB_ORGANIZER_CONFIG=${configPath}"\r
"${process.execPath}" "${hostPath}"\r
`
    );
  } else {
    fs.writeFileSync(
      launcherPath,
      `#!/bin/sh
FIREFOX_TAB_ORGANIZER_CONFIG=${shellQuote(configPath)} exec ${shellQuote(process.execPath)} ${shellQuote(hostPath)}
`,
      { mode: 448 }
    );
    fs.chmodSync(launcherPath, 448);
  }
  const template = JSON.parse(fs.readFileSync(path2.join(projectRoot, "native-host", "manifest.template.json"), "utf8"));
  template.path = launcherPath;
  fs.writeFileSync(manifestPath, `${JSON.stringify(template, null, 2)}
`);
  if (fs.existsSync(legacyManifestPath)) fs.rmSync(legacyManifestPath);
  return { configPath, dataDir, launcherPath, manifestPath, legacyManifestPath };
}

// scripts/install-native-host.mjs
function run(command, args, { tolerateFailure = false } = {}) {
  const result = spawnSync(command, args, { encoding: "utf8", stdio: "pipe" });
  if (result.status !== 0 && !tolerateFailure) {
    throw new Error(`${command} failed: ${result.stderr || result.stdout || `exit ${result.status}`}`);
  }
}
ensureRuntimeConfig({ force: process.argv.includes("--force") });
migrateLegacySnapshots();
var files = writeNativeHostFiles();
if (process.platform === "win32") {
  const key = `HKCU\\Software\\Mozilla\\NativeMessagingHosts\\${NATIVE_HOST_NAME}`;
  const legacyKey = `HKCU\\Software\\Mozilla\\NativeMessagingHosts\\${LEGACY_NATIVE_HOST_NAME}`;
  run("reg.exe", ["ADD", key, "/ve", "/t", "REG_SZ", "/d", files.manifestPath, "/f"]);
  run("reg.exe", ["DELETE", legacyKey, "/f"], { tolerateFailure: true });
}
process.stdout.write(
  [
    `Registered Firefox native-messaging host for ${process.platform}.`,
    `Manifest: ${files.manifestPath}`,
    `Runtime config: ${files.configPath}`,
    "Install or reload the signed Firefox extension, then restart Codex if its MCP configuration changed.",
    ""
  ].join("\n")
);
