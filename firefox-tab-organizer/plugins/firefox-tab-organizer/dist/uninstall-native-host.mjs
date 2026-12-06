// scripts/uninstall-native-host.mjs
import fs from "node:fs";
import { spawnSync } from "node:child_process";
import path2 from "node:path";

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
function nativeManifestDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (platform === "win32") return userDataDirectory({ platform, env, home });
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Mozilla", "NativeMessagingHosts");
  }
  return path.join(home, ".mozilla", "native-messaging-hosts");
}

// scripts/uninstall-native-host.mjs
if (process.platform === "win32") {
  for (const name of [NATIVE_HOST_NAME, LEGACY_NATIVE_HOST_NAME]) {
    spawnSync("reg.exe", ["DELETE", `HKCU\\Software\\Mozilla\\NativeMessagingHosts\\${name}`, "/f"], {
      stdio: "ignore"
    });
  }
}
var manifestDir = nativeManifestDirectory();
for (const name of [NATIVE_HOST_NAME, LEGACY_NATIVE_HOST_NAME]) {
  fs.rmSync(path2.join(manifestDir, `${name}.json`), { force: true });
}
var dataDir = userDataDirectory();
for (const launcher of ["run-native-host.cmd", "run-native-host.sh"]) {
  fs.rmSync(path2.join(dataDir, launcher), { force: true });
}
process.stdout.write(`Removed Firefox native-messaging host registration for ${process.platform}.
`);
process.stdout.write(`Runtime config and recovery snapshots were preserved in ${dataDir}.
`);
