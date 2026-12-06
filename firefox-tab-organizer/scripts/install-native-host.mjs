import { spawnSync } from "node:child_process";
import { LEGACY_NATIVE_HOST_NAME, NATIVE_HOST_NAME } from "../src/paths.mjs";
import { ensureRuntimeConfig, migrateLegacySnapshots, writeNativeHostFiles } from "./native-host-files.mjs";

function run(command, args, { tolerateFailure = false } = {}) {
  const result = spawnSync(command, args, { encoding: "utf8", stdio: "pipe" });
  if (result.status !== 0 && !tolerateFailure) {
    throw new Error(`${command} failed: ${result.stderr || result.stdout || `exit ${result.status}`}`);
  }
}

ensureRuntimeConfig({ force: process.argv.includes("--force") });
migrateLegacySnapshots();
const files = writeNativeHostFiles();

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
    "",
  ].join("\n"),
);
