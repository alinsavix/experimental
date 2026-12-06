// src/preflight.mjs
import fs from "node:fs";
import path2 from "node:path";
import { spawnSync } from "node:child_process";

// src/paths.mjs
import os from "node:os";
import path from "node:path";
var NATIVE_HOST_NAME = "org.lupine.firefox_tab_organizer_bridge";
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
function nativeManifestDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (platform === "win32") return userDataDirectory({ platform, env, home });
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Mozilla", "NativeMessagingHosts");
  }
  return path.join(home, ".mozilla", "native-messaging-hosts");
}

// src/preflight.mjs
var FIREFOX_EXTENSION_ID = "tab-organizer-bridge@firefox.lupine.org";
function queryWindowsRegistration({ run = spawnSync } = {}) {
  const key = `HKCU\\Software\\Mozilla\\NativeMessagingHosts\\${NATIVE_HOST_NAME}`;
  const result = run("reg.exe", ["QUERY", key, "/ve"], {
    encoding: "utf8",
    stdio: "pipe"
  });
  if (result.status !== 0) {
    return {
      ok: false,
      key,
      error: (result.stderr || result.stdout || "Registry key not found").trim()
    };
  }
  const match = result.stdout.match(/\bREG_(?:SZ|EXPAND_SZ)\s+(.+)$/m);
  const manifestPath = match?.[1]?.trim();
  if (!manifestPath) {
    return { ok: false, key, error: "Registry default value does not contain a manifest path" };
  }
  return { ok: true, key, manifestPath: path2.resolve(manifestPath) };
}
function inspectRuntimeConfig(options) {
  const configPath = runtimeConfigPath(options);
  try {
    const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
    const valid = Number.isInteger(config.port) && typeof config.token === "string" && config.token.length >= 32;
    return {
      ok: valid,
      path: configPath,
      ...valid ? { port: config.port } : { error: "Runtime config is missing a valid port or token" }
    };
  } catch (error) {
    return { ok: false, path: configPath, error: error.message };
  }
}
function inspectManifest(manifestPath) {
  if (!manifestPath || !fs.existsSync(manifestPath)) {
    return { ok: false, path: manifestPath, error: "Native-messaging manifest does not exist" };
  }
  let manifest;
  try {
    manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  } catch (error) {
    return { ok: false, path: manifestPath, error: `Cannot parse native-messaging manifest: ${error.message}` };
  }
  const errors = [];
  if (manifest.name !== NATIVE_HOST_NAME) errors.push(`name must be ${NATIVE_HOST_NAME}`);
  if (manifest.type !== "stdio") errors.push("type must be stdio");
  if (!manifest.allowed_extensions?.includes(FIREFOX_EXTENSION_ID)) {
    errors.push(`allowed_extensions must include ${FIREFOX_EXTENSION_ID}`);
  }
  if (typeof manifest.path !== "string" || !manifest.path) errors.push("path is missing");
  return {
    ok: errors.length === 0,
    path: manifestPath,
    hostName: manifest.name,
    launcherPath: manifest.path,
    ...errors.length ? { error: errors.join("; ") } : {}
  };
}
function inspectLauncher(launcherPath, platform) {
  if (!launcherPath || !fs.existsSync(launcherPath)) {
    return { ok: false, path: launcherPath ?? null, error: "Launcher does not exist" };
  }
  let contents;
  try {
    contents = fs.readFileSync(launcherPath, "utf8");
  } catch (error) {
    return { ok: false, path: launcherPath, error: `Cannot read launcher: ${error.message}` };
  }
  const command = platform === "win32" ? contents.match(/^\s*"([^"\r\n]+)"\s+"([^"\r\n]+)"\s*$/m) : contents.match(/\bexec\s+'([^'\r\n]+)'\s+'([^'\r\n]+)'/m);
  if (!command) {
    return { ok: false, path: launcherPath, error: "Launcher command could not be parsed" };
  }
  const runtimePath = command[1];
  const hostPath = command[2];
  const runtimeExists = fs.existsSync(runtimePath);
  const hostExists = fs.existsSync(hostPath);
  const missing = [
    ...runtimeExists ? [] : [`runtime does not exist: ${runtimePath}`],
    ...hostExists ? [] : [`native host does not exist: ${hostPath}`]
  ];
  return {
    ok: missing.length === 0,
    path: launcherPath,
    runtimePath,
    hostPath,
    runtimeExists,
    hostExists,
    ...missing.length ? { error: missing.join("; ") } : {}
  };
}
function diagnosisFor({ connected, runtimeConfig, registration, manifest, launcher }) {
  if (!runtimeConfig.ok) {
    return {
      code: "runtime_config_invalid",
      summary: "The shared bridge configuration is missing or invalid.",
      nextStep: "Run the packaged native-host installer, then restart Codex."
    };
  }
  if (!registration.ok) {
    return {
      code: "native_host_not_registered",
      summary: "Firefox cannot discover the native-messaging host.",
      nextStep: "Run the packaged native-host installer, then restart Firefox."
    };
  }
  if (!manifest.ok) {
    return {
      code: "native_manifest_invalid",
      summary: "Firefox's native-messaging manifest is missing or invalid.",
      nextStep: "Rerun the packaged native-host installer, then restart Firefox."
    };
  }
  if (!launcher.ok) {
    return {
      code: "native_launcher_missing",
      summary: "The native-messaging manifest points to a missing launcher.",
      nextStep: "Rerun the installer from the currently installed plugin package."
    };
  }
  if (!connected) {
    return {
      code: "firefox_not_connected",
      summary: "Native-host prerequisites look valid, but the Firefox extension is not connected.",
      nextStep: "Reload the signed extension and keep Firefox running; check the Firefox browser console for native-messaging errors."
    };
  }
  return {
    code: "ready",
    summary: "Firefox is connected and native-host prerequisites look valid.",
    nextStep: null
  };
}
function inspectFirefoxConnection({
  connected = false,
  platform = process.platform,
  env = process.env,
  home,
  registryQuery = queryWindowsRegistration
} = {}) {
  const pathOptions = { platform, env, ...home ? { home } : {} };
  const runtimeConfig = inspectRuntimeConfig(pathOptions);
  const registration = platform === "win32" ? registryQuery() : {
    ok: true,
    manifestPath: path2.join(nativeManifestDirectory(pathOptions), `${NATIVE_HOST_NAME}.json`)
  };
  const manifest = inspectManifest(registration.manifestPath);
  const launcher = inspectLauncher(manifest.launcherPath, platform);
  return {
    connected,
    platform,
    diagnosis: diagnosisFor({ connected, runtimeConfig, registration, manifest, launcher }),
    checks: {
      runtimeConfig,
      nativeHostRegistration: registration,
      nativeManifest: manifest,
      nativeLauncher: launcher
    }
  };
}

// scripts/preflight.mjs
process.stdout.write(`${JSON.stringify(inspectFirefoxConnection(), null, 2)}
`);
