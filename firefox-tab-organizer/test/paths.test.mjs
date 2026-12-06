import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import {
  nativeManifestDirectory,
  runtimeConfigPath,
  snapshotDirectory,
  userDataDirectory,
} from "../src/paths.mjs";

test("Windows paths use per-user local app data", () => {
  const options = { platform: "win32", home: "C:\\Users\\Ada", env: { LOCALAPPDATA: "D:\\Local" } };
  assert.equal(userDataDirectory(options), path.join("D:\\Local", "Lupine", "FirefoxTabOrganizer"));
  assert.equal(runtimeConfigPath(options), path.join("D:\\Local", "Lupine", "FirefoxTabOrganizer", "config.json"));
  assert.equal(snapshotDirectory(options), path.join("D:\\Local", "Lupine", "FirefoxTabOrganizer", "snapshots"));
});

test("macOS native manifest uses Firefox's per-user directory", () => {
  assert.equal(
    nativeManifestDirectory({ platform: "darwin", home: "/Users/ada" }),
    path.join("/Users/ada", "Library", "Application Support", "Mozilla", "NativeMessagingHosts"),
  );
});

test("Linux paths honor XDG data while Firefox manifest stays under home", () => {
  const options = { platform: "linux", home: "/home/ada", env: { XDG_DATA_HOME: "/data/ada" } };
  assert.equal(userDataDirectory(options), path.join("/data/ada", "lupine", "firefox-tab-organizer"));
  assert.equal(
    nativeManifestDirectory(options),
    path.join("/home/ada", ".mozilla", "native-messaging-hosts"),
  );
});

test("explicit runtime overrides remain supported", () => {
  const options = {
    platform: "linux",
    home: "/home/ada",
    env: {
      FIREFOX_TAB_ORGANIZER_DATA_DIR: "/custom/data",
      FIREFOX_TAB_ORGANIZER_CONFIG: "/custom/config.json",
      FIREFOX_TAB_ORGANIZER_SNAPSHOT_DIR: "/custom/snapshots",
    },
  };
  assert.equal(userDataDirectory(options), path.resolve("/custom/data"));
  assert.equal(runtimeConfigPath(options), path.resolve("/custom/config.json"));
  assert.equal(snapshotDirectory(options), path.resolve("/custom/snapshots"));
});
