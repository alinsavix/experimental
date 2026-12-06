import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ensureRuntimeConfig } from "./native-host-files.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const runtimeDir = path.join(root, "runtime");
const force = process.argv.includes("--force");

fs.mkdirSync(runtimeDir, { recursive: true });
const configPath = ensureRuntimeConfig({ force });

const snippet = [
  "[mcp_servers.firefox_tabs]",
  `command = ${JSON.stringify(process.execPath)}`,
  `args = [${JSON.stringify(path.join(root, "src", "mcp-server.mjs"))}]`,
  `cwd = ${JSON.stringify(root)}`,
  "startup_timeout_sec = 20",
  "tool_timeout_sec = 60",
  "",
].join("\n");
fs.writeFileSync(path.join(runtimeDir, "codex-config.toml"), snippet);

process.stdout.write(`Runtime config: ${configPath}\nCodex snippet: ${path.join(runtimeDir, "codex-config.toml")}\n`);
