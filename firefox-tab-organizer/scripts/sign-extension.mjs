import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const sourceDir = path.join(root, "extension");
const artifactsDir = path.join(root, "artifacts", "amo");
const amoMetadataPath = path.join(root, "amo-metadata.json");
const channel = process.env.AMO_CHANNEL ?? "unlisted";
const install = process.argv.includes("--install");

if (!process.env.AMO_API_KEY || !process.env.AMO_API_SECRET) {
  console.error("Set AMO_API_KEY and AMO_API_SECRET before signing.");
  process.exit(2);
}

await fs.mkdir(artifactsDir, { recursive: true });

const npx = process.platform === "win32" ? "npx.cmd" : "npx";
const args = [
  "--yes",
  "web-ext",
  "sign",
  "--source-dir", sourceDir,
  "--artifacts-dir", artifactsDir,
  "--amo-metadata", amoMetadataPath,
  "--channel", channel,
  "--approval-timeout", "600000",
];

const command = process.platform === "win32" ? process.execPath : npx;
const commandArgs = process.platform === "win32"
  ? [path.join(path.dirname(process.execPath), "node_modules", "npm", "bin", "npx-cli.js"), ...args]
  : args;

const exitCode = await new Promise((resolve, reject) => {
  const child = spawn(command, commandArgs, {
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
  .filter((name) => name.toLowerCase().endsWith(".xpi"))
  .map((name) => path.join(artifactsDir, name));
if (!artifacts.length) throw new Error(`web-ext completed but no XPI was found in ${artifactsDir}`);

const signedXpi = (await Promise.all(artifacts.map(async (file) => ({
  file,
  mtime: (await fs.stat(file)).mtimeMs,
})))).sort((a, b) => b.mtime - a.mtime)[0].file;

console.log(`Signed XPI: ${signedXpi}`);

if (install) {
  const opener = process.platform === "win32" ? "powershell.exe" : process.platform === "darwin" ? "open" : "xdg-open";
  const openerArgs = process.platform === "win32"
    ? ["-NoProfile", "-Command", "Start-Process", signedXpi]
    : [signedXpi];
  spawn(opener, openerArgs, { detached: true, stdio: "ignore", shell: false }).unref();
  console.log("Opened the signed XPI. Confirm Add in Firefox to install it.");
}
