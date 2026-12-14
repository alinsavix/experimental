import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const channel = process.env.AMO_CHANNEL ?? "unlisted";

if (!["listed", "unlisted"].includes(channel)) {
  console.error("AMO_CHANNEL must be listed or unlisted.");
  process.exit(2);
}
if (!process.env.AMO_API_KEY || !process.env.AMO_API_SECRET) {
  console.error("Create .amo-credentials.json or set AMO_API_KEY and AMO_API_SECRET before signing.");
  process.exit(2);
}

// Each submission gets its own directory, so an old XPI cannot be installed by mistake.
const artifactsRoot = path.join(root, "artifacts", "amo");
await fs.mkdir(artifactsRoot, { recursive: true });
const artifactsDir = await fs.mkdtemp(path.join(artifactsRoot, "submission-"));
const webExt = path.join(root, "node_modules", "web-ext", "bin", "web-ext.js");
const exitCode = await new Promise((resolve, reject) => {
  const child = spawn(process.execPath, [
    webExt, "sign",
    "--source-dir", path.join(root, "extension"),
    "--artifacts-dir", artifactsDir,
    "--amo-metadata", path.join(root, "amo-metadata.json"),
    "--channel", channel,
    "--approval-timeout", "600000",
  ], {
    cwd: root,
    stdio: "inherit",
    shell: false,
    env: {
      ...process.env,
      WEB_EXT_API_KEY: process.env.AMO_API_KEY,
      WEB_EXT_API_SECRET: process.env.AMO_API_SECRET,
    },
  });
  child.on("error", reject);
  child.on("exit", (code, signal) => resolve(signal ? 1 : (code ?? 1)));
});
if (exitCode !== 0) process.exit(exitCode);

const artifacts = (await fs.readdir(artifactsDir))
  .filter((name) => name.toLowerCase().endsWith(".xpi"));
if (artifacts.length !== 1) {
  throw new Error(`Expected one signed XPI in ${artifactsDir}; found ${artifacts.length}. Check the submission in Mozilla's Developer Hub before trying again.`);
}
const signedXpi = path.join(artifactsDir, artifacts[0]);
console.log(`Signed XPI: ${signedXpi}`);

if (process.argv.includes("--install")) {
  const opener = process.platform === "win32" ? "powershell.exe"
    : process.platform === "darwin" ? "open" : "xdg-open";
  const args = process.platform === "win32"
    ? ["-NoProfile", "-Command", "Start-Process -FilePath $env:YSD_SIGNED_XPI"]
    : [signedXpi];
  const openerCode = await new Promise((resolve, reject) => {
    const child = spawn(opener, args, {
      stdio: "inherit",
      shell: false,
      env: { ...process.env, YSD_SIGNED_XPI: signedXpi },
    });
    child.on("error", reject);
    child.on("exit", (code) => resolve(code ?? 1));
  });
  if (openerCode !== 0) {
    throw new Error(`Could not open the signed XPI. Install it manually from ${signedXpi}`);
  }
  console.log("Opened the signed XPI with its default application. Confirm Add in Firefox to install it.");
}
