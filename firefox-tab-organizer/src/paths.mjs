import os from "node:os";
import path from "node:path";

export const NATIVE_HOST_NAME = "org.lupine.firefox_tab_organizer_bridge";
export const LEGACY_NATIVE_HOST_NAME = "com.openai.firefox_tab_organizer";

export function userDataDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (env.FIREFOX_TAB_ORGANIZER_DATA_DIR) return path.resolve(env.FIREFOX_TAB_ORGANIZER_DATA_DIR);
  if (platform === "win32") {
    return path.join(env.LOCALAPPDATA || path.join(home, "AppData", "Local"), "Lupine", "FirefoxTabOrganizer");
  }
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Lupine", "FirefoxTabOrganizer");
  }
  return path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "lupine", "firefox-tab-organizer");
}

export function runtimeConfigPath(options = {}) {
  const env = options.env ?? process.env;
  return path.resolve(env.FIREFOX_TAB_ORGANIZER_CONFIG || path.join(userDataDirectory(options), "config.json"));
}

export function snapshotDirectory(options = {}) {
  const env = options.env ?? process.env;
  return path.resolve(env.FIREFOX_TAB_ORGANIZER_SNAPSHOT_DIR || path.join(userDataDirectory(options), "snapshots"));
}

export function nativeManifestDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (platform === "win32") return userDataDirectory({ platform, env, home });
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Mozilla", "NativeMessagingHosts");
  }
  return path.join(home, ".mozilla", "native-messaging-hosts");
}
