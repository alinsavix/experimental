import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import vm from "node:vm";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const normalConfirmation = "APPLY APPROVED CLOSE PLAN";
const activeConfirmation = "APPLY APPROVED CLOSE PLAN INCLUDING ACTIVE TABS";

for (const entry of ["src/mcp-server.mjs", "plugins/firefox-tab-organizer/dist/mcp-server.mjs"]) {
  test(`${entry}: approved active closures preserve selection and protection checks`, { timeout: 30_000 }, async (t) => {
    const fixture = await startFixture(t, entry);
    const { call, tabs, removed } = fixture;
    const tools = await fixture.client.listTools();
    const schema = tools.tools.find((tool) => tool.name === "tabs_plan_close").inputSchema;
    assert.equal(schema.properties.includeActive.default, false);

    await t.test("default plan protects active, pinned, audible, and private tabs", async () => {
      tabs.clear();
      addTab(tabs, 1, { active: true });
      addTab(tabs, 2);
      addTab(tabs, 3, { pinned: true });
      addTab(tabs, 4, { audible: true });
      addTab(tabs, 5, { incognito: true });
      const plan = await call("tabs_plan_close", { tabIds: [1, 2, 3, 4, 5], reason: "review" });
      assert.deepEqual(plan.closableTabs.map((tab) => tab.id), [2]);
      assert.deepEqual(plan.protectedTabs.map((tab) => tab.id), [1, 3, 4, 5]);
      const snapshot = JSON.parse(await fs.readFile(plan.snapshot.filePath, "utf8"));
      assert.deepEqual(snapshot.tabs.map((tab) => tab.id), [1, 2, 3, 4]);
      tabs.get(2).active = true;
      const result = await call("tabs_apply_close", { planId: plan.planId, confirmation: normalConfirmation });
      assert.equal(result.closed.length, 0);
      assert.deepEqual(result.skippedChangedOrProtected.map((tab) => tab.id), [2]);
      assert.deepEqual(removed, []);
    });

    await t.test("one approved selection closes active tabs, including a tab focused during review", async () => {
      tabs.clear();
      removed.length = 0;
      addTab(tabs, 10, { active: true });
      addTab(tabs, 11);
      addTab(tabs, 12, { pinned: true, active: true });
      addTab(tabs, 13, { audible: true, active: true });
      addTab(tabs, 14, { incognito: true, active: true });
      addTab(tabs, 15, { active: true }); // Not in the approved selection.
      const plan = await call("tabs_plan_close", {
        tabIds: [10, 11, 12, 13, 14], reason: "user approved numbered batch", includeActive: true,
      });
      assert.equal(plan.confirmationRequired, activeConfirmation);
      assert.deepEqual(plan.closableTabs.map((tab) => tab.id), [10, 11]);
      assert.deepEqual(plan.includedActiveTabs.map((tab) => tab.id), [10]);
      const rejected = await fixture.client.callTool({ name: "tabs_apply_close", arguments: {
        planId: plan.planId, confirmation: normalConfirmation,
      } });
      assert.equal(rejected.isError, true);
      assert.deepEqual(removed, []);
      tabs.get(11).active = true;
      const result = await call("tabs_apply_close", { planId: plan.planId, confirmation: plan.confirmationRequired });
      assert.deepEqual(result.closed.map((tab) => tab.id), [10, 11]);
      assert.deepEqual(removed, [10, 11]);
      assert.ok(tabs.has(15));
      const replay = await fixture.client.callTool({ name: "tabs_apply_close", arguments: {
        planId: plan.planId, confirmation: plan.confirmationRequired,
      } });
      assert.equal(replay.isError, true);
    });

    await t.test("active opt-in also works when no selected tab was initially active", async () => {
      tabs.clear();
      removed.length = 0;
      addTab(tabs, 20);
      const plan = await call("tabs_plan_close", { tabIds: [20], reason: "approved", includeActive: true });
      assert.equal(plan.confirmationRequired, activeConfirmation);
      assert.deepEqual(plan.includedActiveTabs, []);
      tabs.get(20).active = true;
      const result = await call("tabs_apply_close", { planId: plan.planId, confirmation: plan.confirmationRequired });
      assert.deepEqual(result.closed.map((tab) => tab.id), [20]);
    });

    await t.test("active opt-in does not override changed URLs, titles, or protections", async () => {
      tabs.clear();
      removed.length = 0;
      for (let id = 30; id <= 36; id++) addTab(tabs, id, { active: true });
      const plan = await call("tabs_plan_close", {
        tabIds: [...tabs.keys()], reason: "approved", includeActive: true,
      });
      tabs.get(30).url += "/changed";
      tabs.get(31).title += " changed";
      tabs.get(32).pinned = true;
      tabs.get(33).audible = true;
      tabs.get(34).incognito = true;
      tabs.delete(35);
      const result = await call("tabs_apply_close", { planId: plan.planId, confirmation: plan.confirmationRequired });
      assert.deepEqual(result.closed.map((tab) => tab.id), [36]);
      assert.deepEqual(removed, [36]);
      assert.deepEqual(result.skippedChangedOrProtected.map((tab) => tab.id), [30, 31, 32, 33, 34]);
    });
  });
}

function addTab(tabs, id, overrides = {}) {
  tabs.set(id, { id, windowId: 1, index: id, title: `Tab ${id}`, url: `https://example.test/${id}`,
    active: false, pinned: false, audible: false, incognito: false, ...overrides });
}

async function startFixture(t, entry) {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "firefox-close-test-"));
  let client;
  let socket;
  t.after(async () => {
    socket?.destroy();
    await client?.close();
    await fs.rm(directory, { recursive: true, force: true });
  });
  const reservation = net.createServer();
  await new Promise((resolve) => reservation.listen(0, "127.0.0.1", resolve));
  const port = reservation.address().port;
  await new Promise((resolve) => reservation.close(resolve));
  const token = "test-only-token-".repeat(4);
  const configPath = path.join(directory, "config.json");
  await fs.writeFile(configPath, JSON.stringify({ port, token }));
  client = new Client({ name: "isolated-close-test", version: "1.0.0" });
  await client.connect(new StdioClientTransport({
    command: process.execPath, args: [path.join(root, entry)], cwd: root, stderr: "pipe",
    env: { ...process.env, FIREFOX_TAB_ORGANIZER_CONFIG: configPath,
      FIREFOX_TAB_ORGANIZER_SNAPSHOT_DIR: path.join(directory, "snapshots") },
  }));

  // Run the real extension handler against fake browser tabs, over an isolated socket.
  const tabs = new Map();
  const removed = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { socket.write(`${JSON.stringify(message)}\n`); },
  };
  socket = net.createConnection({ host: "127.0.0.1", port });
  await new Promise((resolve, reject) => { socket.once("connect", resolve); socket.once("error", reject); });
  const lines = readline.createInterface({ input: socket });
  const ready = new Promise((resolve) => {
    lines.on("line", (line) => {
      const message = JSON.parse(line);
      if (message.type === "hello_ack") resolve();
      else void nativePort.onMessage.listener(message);
    });
  });
  socket.write(`${JSON.stringify({ type: "hello", role: "firefox-native-host", protocolVersion: 1, token })}\n`);
  await ready;
  const browser = {
    runtime: { connectNative: () => nativePort, getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} } },
    tabs: {
      get: async (id) => {
        if (!tabs.has(id)) throw new Error("Tab missing");
        return structuredClone(tabs.get(id));
      },
      remove: async (id) => { removed.push(id); tabs.delete(id); },
    },
  };
  vm.runInNewContext(await fs.readFile(path.join(root, "extension/background.js"), "utf8"), {
    browser, console, setTimeout: () => 0, Date,
  });
  return { client, tabs, removed, async call(name, args) {
    const result = await client.callTool({ name, arguments: args });
    assert.ok(!result.isError, result.content?.[0]?.text);
    return result.structuredContent ?? JSON.parse(result.content[0].text);
  } };
}
