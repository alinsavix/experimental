import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

test("extension getTabs handler accepts the bridge parameter object", async () => {
  const requests = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const tabs = new Map([
    [4, { id: 4, windowId: 1, index: 0, title: "Four", url: "https://example.com/4" }],
    [7, { id: 7, windowId: 1, index: 1, title: "Seven", url: "https://example.com/7" }],
  ]);
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: { get: async (id) => {
      if (!tabs.has(id)) throw new Error("missing");
      return tabs.get(id);
    } },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "request-1", method: "getTabs", params: { tabIds: [4, 7] } });
  const response = requests.find((message) => message.id === "request-1");
  assert.deepEqual([...response.result.tabs].map((tab) => tab.id), [4, 7]);
});

test("extension fetches requested tab metadata concurrently", async () => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  let started = 0;
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage() {},
  };
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: { get: async (id) => {
      started += 1;
      await gate;
      return { id, windowId: 1, index: id, title: String(id), url: `https://example.com/${id}` };
    } },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });
  const request = nativePort.onMessage.listener({ id: "request-2", method: "getTabs", params: { tabIds: [1, 2, 3] } });
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(started, 3);
  release();
  await request;
});

test("extension closes active tabs only when explicitly allowed", async () => {
  const requests = [];
  const removed = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const tabs = new Map([
    [1, { id: 1, windowId: 1, index: 0, active: true, title: "Active", url: "https://example.com/active" }],
    [2, { id: 2, windowId: 1, index: 1, active: false, title: "Inactive", url: "https://example.com/inactive" }],
  ]);
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      get: async (id) => tabs.get(id),
      remove: async (id) => { removed.push(id); },
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({
    id: "close-protected",
    method: "closeTabs",
    params: { tabIds: [1, 2] },
  });
  const protectedResponse = requests.find((message) => message.id === "close-protected");
  assert.deepEqual(removed, [2]);
  assert.deepEqual([...protectedResponse.result.skipped].map(({ tab }) => tab.id), [1]);
  assert.deepEqual([...protectedResponse.result.skipped[0].reasons], ["active"]);

  await nativePort.onMessage.listener({
    id: "close-active",
    method: "closeTabs",
    params: { tabIds: [1], allowActive: true },
  });
  const activeResponse = requests.find((message) => message.id === "close-active");
  assert.deepEqual(removed, [2, 1]);
  assert.deepEqual([...activeResponse.result.closed].map((tab) => tab.id), [1]);
});

test("extension focuses the window before the tab and reports actual foreground state", async () => {
  const requests = [];
  const calls = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const tab = { id: 9, windowId: 4, active: false, title: "Nine", url: "https://example.com/9" };
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      get: async () => ({ ...tab }),
      update: async () => { calls.push("tab-update"); tab.active = true; return { ...tab }; },
    },
    windows: {
      update: async () => { calls.push("window-update"); },
      get: async () => ({ id: 4, focused: false }),
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "focus-1", method: "focusTab", params: { tabId: 9 } });
  const response = requests.find((message) => message.id === "focus-1");
  assert.deepEqual(calls, ["window-update", "tab-update"]);
  assert.equal(response.result.tab.active, true);
  assert.equal(response.result.windowFocused, false);
  assert.equal(response.result.focused, false);
});

test("extension reports tabs that disappear during a move", async () => {
  const requests = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      move: async () => {},
      get: async (id) => id === 1 ? { id, windowId: 2, index: 0, title: "One", url: "https://example.com/1" } : (() => { throw new Error("missing"); })(),
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "move-1", method: "moveTabs", params: { tabIds: [1, 2], index: 0 } });
  const response = requests.find((message) => message.id === "move-1");
  assert.deepEqual(Array.from(response.result.tabs, (tab) => tab.id), [1]);
  assert.deepEqual(Array.from(response.result.missingTabIds), [2]);
});

test("extension opens a new window around selected tabs with pinned tabs first", async () => {
  const requests = [];
  const calls = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const tabs = new Map([
    [1, { id: 1, windowId: 4, index: 0, title: "One", pinned: false }],
    [2, { id: 2, windowId: 4, index: 1, title: "Two", pinned: true }],
    [3, { id: 3, windowId: 5, index: 0, title: "Three", pinned: false }],
  ]);
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      get: async (id) => tabs.get(id),
      move: async (ids, properties) => {
        calls.push(["move", [...ids], { ...properties }]);
        ids.forEach((id, index) => tabs.set(id, { ...tabs.get(id), windowId: properties.windowId, index: index + 1 }));
      },
    },
    windows: {
      get: async (id) => ({ id, type: "normal" }),
      create: async (properties) => {
        calls.push(["create", { ...properties }]);
        const tab = tabs.get(properties.tabId);
        tabs.set(tab.id, { ...tab, windowId: 9, index: 0 });
        return { id: 9 };
      },
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "new-window", method: "moveTabsToNewWindow", params: { tabIds: [1, 2, 3] } });
  const response = requests.find((message) => message.id === "new-window");
  assert.deepEqual(calls, [
    ["create", { tabId: 2, incognito: false }],
    ["move", [1, 3], { windowId: 9, index: -1 }],
  ]);
  assert.equal(response.result.windowId, 9);
  assert.deepEqual(Array.from(response.result.tabs, (tab) => tab.id), [1, 2, 3]);
  assert.deepEqual(Array.from(response.result.missingTabIds), []);
  assert.deepEqual(Array.from(response.result.unmovedTabIds), []);
});

test("extension rejects mixed private tabs before opening a window", async () => {
  const requests = [];
  let created = false;
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      get: async (id) => ({ id, windowId: id, incognito: id === 2 }),
    },
    windows: {
      create: async () => { created = true; },
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "mixed-private", method: "moveTabsToNewWindow", params: { tabIds: [1, 2] } });
  assert.equal(created, false);
  assert.match(requests.find((message) => message.id === "mixed-private").error.message, /Private and non-private/);
});

test("extension reports tabs left behind when a new-window move fails", async () => {
  const requests = [];
  const nativePort = {
    onMessage: { addListener(listener) { this.listener = listener; } },
    onDisconnect: { addListener() {} },
    postMessage(message) { requests.push(message); },
  };
  const tabs = new Map([
    [1, { id: 1, windowId: 4, index: 0, title: "One" }],
    [2, { id: 2, windowId: 4, index: 1, title: "Two" }],
  ]);
  const browser = {
    runtime: {
      connectNative: () => nativePort,
      getManifest: () => ({ version: "test" }),
      onMessage: { addListener() {} },
    },
    tabs: {
      get: async (id) => tabs.get(id),
      move: async () => { throw new Error("move denied"); },
    },
    windows: {
      get: async (id) => ({ id, type: "normal" }),
      create: async () => {
        tabs.set(1, { ...tabs.get(1), windowId: 9 });
        return { id: 9 };
      },
    },
  };
  const source = await fs.readFile(path.join(projectRoot, "extension", "background.js"), "utf8");
  vm.runInNewContext(source, { browser, console, setTimeout: () => 0, Date });

  await nativePort.onMessage.listener({ id: "partial-move", method: "moveTabsToNewWindow", params: { tabIds: [1, 2] } });
  const response = requests.find((message) => message.id === "partial-move");
  assert.equal(response.result.windowId, 9);
  assert.deepEqual(Array.from(response.result.tabs, (tab) => tab.id), [1]);
  assert.deepEqual(Array.from(response.result.unmovedTabIds), [2]);
  assert.equal(response.result.moveError, "move denied");
});
