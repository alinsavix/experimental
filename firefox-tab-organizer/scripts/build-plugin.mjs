import fs from "node:fs";
import path from "node:path";
import { build } from "esbuild";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pluginRoot = path.join(root, "plugins", "firefox-tab-organizer");
const dist = path.join(pluginRoot, "dist");

fs.mkdirSync(dist, { recursive: true });
for (const name of ["mcp-server", "native-host", "install-native-host", "uninstall-native-host", "preflight"]) {
  fs.rmSync(path.join(dist, name + ".js"), { force: true });
  fs.rmSync(path.join(dist, name + ".mjs"), { force: true });
}

const entries = {
  "mcp-server": path.join(root, "src", "mcp-server.mjs"),
  "native-host": path.join(root, "native-host", "host.mjs"),
  "install-native-host": path.join(root, "scripts", "install-native-host.mjs"),
  "uninstall-native-host": path.join(root, "scripts", "uninstall-native-host.mjs"),
  preflight: path.join(root, "scripts", "preflight.mjs"),
};

await build({
  entryPoints: entries,
  outdir: dist,
  entryNames: "[name]",
  outExtension: { ".js": ".mjs" },
  bundle: true,
  format: "esm",
  platform: "node",
  target: "node18",
  sourcemap: false,
  legalComments: "none",
});

for (const relative of [
  ".codex-plugin/plugin.json",
  ".mcp.json",
  "native-host/manifest.template.json",
  "skills/organize-firefox-tabs/SKILL.md",
  "skills/organize-firefox-tabs/agents/openai.yaml",
  "LICENSE",
]) {
  const source = path.join(root, relative);
  const destination = path.join(pluginRoot, relative);
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.copyFileSync(source, destination);
}

process.stdout.write(`Built Codex plugin package at ${pluginRoot}\n`);
