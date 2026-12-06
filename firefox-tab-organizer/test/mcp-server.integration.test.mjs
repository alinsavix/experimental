import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

async function unusedPort() {
  const server = net.createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
}

test("MCP server starts and publishes the expected safe tools", async (t) => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "firefox-tabs-mcp-"));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  const configPath = path.join(directory, "config.json");
  await fs.writeFile(configPath, JSON.stringify({ port: await unusedPort(), token: "b".repeat(64) }));

  const transport = new StdioClientTransport({
    command: process.execPath,
    args: [path.join(projectRoot, "src", "mcp-server.mjs")],
    cwd: projectRoot,
    env: { ...process.env, FIREFOX_TAB_ORGANIZER_CONFIG: configPath },
    stderr: "pipe",
  });
  const client = new Client({ name: "test-client", version: "1.0.0" });
  t.after(async () => client.close());
  await client.connect(transport);

  const tools = await client.listTools();
  const names = new Set(tools.tools.map((tool) => tool.name));
  for (const expected of [
    "firefox_status",
    "tabs_list",
    "tabs_analyze",
    "tabs_plan_close",
    "tabs_apply_close",
    "tabs_group",
    "tabs_move_to_new_window",
  ]) {
    assert.ok(names.has(expected), `missing tool ${expected}`);
  }

  const planClose = tools.tools.find((tool) => tool.name === "tabs_plan_close");
  assert.ok(planClose.inputSchema.properties.includeActive);
  assert.equal(planClose.inputSchema.properties.includeActive.default, false);

  const moveToNewWindow = tools.tools.find((tool) => tool.name === "tabs_move_to_new_window");
  assert.ok(moveToNewWindow.inputSchema.required.includes("tabIds"));

  const applyClose = tools.tools.find((tool) => tool.name === "tabs_apply_close");
  const confirmationSchema = applyClose.inputSchema.properties.confirmation;
  assert.deepEqual(
    new Set(
      confirmationSchema.enum ?? confirmationSchema.anyOf?.map((choice) => choice.const),
    ),
    new Set([
      "APPLY APPROVED CLOSE PLAN",
      "APPLY APPROVED CLOSE PLAN INCLUDING ACTIVE TABS",
    ]),
  );

  const status = await client.callTool({ name: "firefox_status", arguments: {} });
  assert.match(status.content[0].text, /"connected": false/);
  assert.match(status.content[0].text, /"diagnosis"/);
  assert.match(status.content[0].text, /"runtimeConfig"/);
});
