import fs from "node:fs";
import path from "node:path";
import { randomBytes, randomInt } from "node:crypto";
import { fileURLToPath } from "node:url";
import {
  LEGACY_NATIVE_HOST_NAME,
  NATIVE_HOST_NAME,
  nativeManifestDirectory,
  runtimeConfigPath,
  snapshotDirectory,
  userDataDirectory,
} from "../src/paths.mjs";

export const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function shellQuote(value) {
  return `'${String(value).replaceAll("'", `'\\''`)}'`;
}

export function ensureRuntimeConfig({ force = false } = {}) {
  const configPath = runtimeConfigPath();
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  if (!fs.existsSync(configPath) || force) {
    const legacyPath = path.join(projectRoot, "runtime", "config.json");
    if (!force && fs.existsSync(legacyPath)) {
      fs.copyFileSync(legacyPath, configPath);
    } else {
      fs.writeFileSync(
        configPath,
        `${JSON.stringify({ port: randomInt(49152, 65535), token: randomBytes(32).toString("hex") }, null, 2)}\n`,
        { mode: 0o600 },
      );
    }
  }
  if (process.platform !== "win32") fs.chmodSync(configPath, 0o600);
  return configPath;
}

export function migrateLegacySnapshots() {
  const legacyDirectory = path.join(projectRoot, "data", "snapshots");
  const destination = snapshotDirectory();
  if (!fs.existsSync(legacyDirectory)) return destination;
  fs.mkdirSync(destination, { recursive: true });
  fs.cpSync(legacyDirectory, destination, { recursive: true, force: false, errorOnExist: false });
  return destination;
}

export function resolveNativeHostPath(root = projectRoot) {
  const packagedHostPath = path.join(root, "dist", "native-host.mjs");
  if (fs.existsSync(packagedHostPath)) return packagedHostPath;

  const sourceHostPath = path.join(root, "native-host", "host.mjs");
  if (fs.existsSync(sourceHostPath)) return sourceHostPath;

  throw new Error(`Cannot find a native host under ${root}`);
}

export function writeNativeHostFiles({ platform = process.platform } = {}) {
  const dataDir = userDataDirectory({ platform });
  const manifestDir = nativeManifestDirectory({ platform });
  const configPath = runtimeConfigPath({ platform });
  const hostPath = resolveNativeHostPath();
  const manifestPath = path.join(manifestDir, `${NATIVE_HOST_NAME}.json`);
  const legacyManifestPath = path.join(manifestDir, `${LEGACY_NATIVE_HOST_NAME}.json`);
  const launcherPath = path.join(dataDir, platform === "win32" ? "run-native-host.cmd" : "run-native-host.sh");

  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(manifestDir, { recursive: true });
  if (platform === "win32") {
    fs.writeFileSync(
      launcherPath,
      `@echo off\r\nset "FIREFOX_TAB_ORGANIZER_CONFIG=${configPath}"\r\n"${process.execPath}" "${hostPath}"\r\n`,
    );
  } else {
    fs.writeFileSync(
      launcherPath,
      `#!/bin/sh\nFIREFOX_TAB_ORGANIZER_CONFIG=${shellQuote(configPath)} exec ${shellQuote(process.execPath)} ${shellQuote(hostPath)}\n`,
      { mode: 0o700 },
    );
    fs.chmodSync(launcherPath, 0o700);
  }

  const template = JSON.parse(fs.readFileSync(path.join(projectRoot, "native-host", "manifest.template.json"), "utf8"));
  template.path = launcherPath;
  fs.writeFileSync(manifestPath, `${JSON.stringify(template, null, 2)}\n`);
  if (fs.existsSync(legacyManifestPath)) fs.rmSync(legacyManifestPath);
  return { configPath, dataDir, launcherPath, manifestPath, legacyManifestPath };
}
