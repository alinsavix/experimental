import fs from "node:fs";
import { spawnSync } from "node:child_process";
import path from "node:path";
import {
  LEGACY_NATIVE_HOST_NAME,
  NATIVE_HOST_NAME,
  nativeManifestDirectory,
  userDataDirectory,
} from "../src/paths.mjs";

if (process.platform === "win32") {
  for (const name of [NATIVE_HOST_NAME, LEGACY_NATIVE_HOST_NAME]) {
    spawnSync("reg.exe", ["DELETE", `HKCU\\Software\\Mozilla\\NativeMessagingHosts\\${name}`, "/f"], {
      stdio: "ignore",
    });
  }
}

const manifestDir = nativeManifestDirectory();
for (const name of [NATIVE_HOST_NAME, LEGACY_NATIVE_HOST_NAME]) {
  fs.rmSync(path.join(manifestDir, `${name}.json`), { force: true });
}
const dataDir = userDataDirectory();
for (const launcher of ["run-native-host.cmd", "run-native-host.sh"]) {
  fs.rmSync(path.join(dataDir, launcher), { force: true });
}

process.stdout.write(`Removed Firefox native-messaging host registration for ${process.platform}.\n`);
process.stdout.write(`Runtime config and recovery snapshots were preserved in ${dataDir}.\n`);
