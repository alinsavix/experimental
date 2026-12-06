"use strict";

const HOST_NAME = "org.lupine.firefox_tab_organizer_bridge";
const RECONNECT_DELAY_MS = 3000;
let port = null;
let reconnectTimer = null;
let connecting = false;
let state = { connected: false, lastError: null, connectedAt: null };

function serializeTab(tab) {
  return {
    id: tab.id,
    windowId: tab.windowId,
    index: tab.index,
    groupId: tab.groupId ?? -1,
    active: Boolean(tab.active),
    pinned: Boolean(tab.pinned),
    audible: Boolean(tab.audible),
    muted: Boolean(tab.mutedInfo?.muted),
    discarded: Boolean(tab.discarded),
    hidden: Boolean(tab.hidden),
    highlighted: Boolean(tab.highlighted),
    incognito: Boolean(tab.incognito),
    lastAccessed: tab.lastAccessed ?? null,
    status: tab.status ?? null,
    title: tab.title ?? "",
    url: tab.url ?? "",
    favIconUrl: tab.favIconUrl ?? null,
    cookieStoreId: tab.cookieStoreId ?? null,
  };
}

async function getTabsByIds(tabIds) {
  const tabs = await Promise.all(
    [...new Set(tabIds)].map(async (id) => {
      try {
        return serializeTab(await browser.tabs.get(id));
      } catch {
        // A tab may have closed between planning and execution.
        return null;
      }
    }),
  );
  return { tabs: tabs.filter(Boolean) };
}

async function getTabs({ tabIds }) {
  return getTabsByIds(tabIds);
}

async function listTabs({ windowId, includePrivate = false } = {}) {
  const query = Number.isInteger(windowId) ? { windowId } : {};
  let tabs = (await browser.tabs.query(query)).filter((tab) => includePrivate || !tab.incognito);
  tabs = tabs.map(serializeTab);

  const windowIds = new Set(tabs.map((tab) => tab.windowId));
  const windows = [];
  for (const id of windowIds) {
    try {
      const win = await browser.windows.get(id);
      windows.push({ id: win.id, focused: win.focused, incognito: win.incognito, state: win.state, type: win.type });
    } catch {
      // Window closed during inventory.
    }
  }

  let groups = [];
  if (browser.tabGroups?.query) {
    try {
      groups = await browser.tabGroups.query({});
    } catch {
      groups = [];
    }
  }

  return {
    tabs,
    windows,
    groups,
    capabilities: {
      tabGroups: Boolean(browser.tabs.group && browser.tabGroups?.update),
      nativeMessaging: true,
      closeActiveTabsWithExplicitOptIn: true,
    },
  };
}

async function closeTabs({ tabIds, allowPinned = false, allowActive = false, allowAudible = false }) {
  const { tabs } = await getTabsByIds(tabIds);
  const closed = [];
  const skipped = [];
  for (const tab of tabs) {
    const reasons = [];
    if (tab.pinned && !allowPinned) reasons.push("pinned");
    if (tab.active && !allowActive) reasons.push("active");
    if (tab.audible && !allowAudible) reasons.push("audible");
    if (reasons.length) {
      skipped.push({ tab, reasons });
      continue;
    }
    try {
      await browser.tabs.remove(tab.id);
      closed.push(tab);
    } catch (error) {
      skipped.push({ tab, reasons: [error.message] });
    }
  }
  return { closed, skipped };
}

async function groupTabs({ tabIds, title, color, collapsed = false }) {
  if (!browser.tabs.group || !browser.tabGroups?.update) {
    throw new Error("This Firefox version does not support tab groups through WebExtensions.");
  }
  const { tabs } = await getTabsByIds(tabIds);
  const pinned = tabs.filter((tab) => tab.pinned);
  if (pinned.length) throw new Error(`Refusing to unpin grouped tabs: ${pinned.map((tab) => tab.id).join(", ")}`);
  if (tabs.length !== new Set(tabIds).size) throw new Error("One or more tabs no longer exist");
  const groupId = await browser.tabs.group({ tabIds });
  const update = { title, collapsed };
  if (color) update.color = color;
  const group = await browser.tabGroups.update(groupId, update);
  return { group };
}

async function moveTabs({ tabIds, index, windowId }) {
  const properties = { index };
  if (Number.isInteger(windowId)) properties.windowId = windowId;
  await browser.tabs.move(tabIds, properties);
  const { tabs } = await getTabsByIds(tabIds);
  return {
    tabs,
    missingTabIds: tabIds.filter((id) => !tabs.some((tab) => tab.id === id)),
  };
}

async function moveTabsToNewWindow({ tabIds }) {
  const uniqueTabIds = [...new Set(tabIds)];
  const { tabs } = await getTabsByIds(uniqueTabIds);
  const missingTabIds = uniqueTabIds.filter((id) => !tabs.some((tab) => tab.id === id));
  if (missingTabIds.length) throw new Error(`Tabs no longer exist: ${missingTabIds.join(", ")}`);
  if (tabs.some((tab) => tab.incognito !== tabs[0].incognito)) {
    throw new Error("Private and non-private tabs cannot share a window.");
  }

  const sourceWindowIds = [...new Set(tabs.map((tab) => tab.windowId))];
  const sourceWindows = await Promise.all(sourceWindowIds.map((id) => browser.windows.get(id)));
  if (sourceWindows.some((window) => window.type !== "normal")) {
    throw new Error("Tabs can only move from normal Firefox windows.");
  }

  // Firefox keeps pinned tabs before unpinned tabs in every window.
  const orderedTabs = [...tabs.filter((tab) => tab.pinned), ...tabs.filter((tab) => !tab.pinned)];
  const newWindow = await browser.windows.create({
    tabId: orderedTabs[0].id,
    incognito: orderedTabs[0].incognito,
  });

  let moveError;
  if (orderedTabs.length > 1) {
    try {
      await browser.tabs.move(orderedTabs.slice(1).map((tab) => tab.id), {
        windowId: newWindow.id,
        index: -1,
      });
    } catch (error) {
      moveError = error.message;
    }
  }

  const { tabs: currentTabs } = await getTabsByIds(uniqueTabIds);
  const movedTabs = currentTabs.filter((tab) => tab.windowId === newWindow.id);
  return {
    windowId: newWindow.id,
    tabs: movedTabs,
    missingTabIds: uniqueTabIds.filter((id) => !currentTabs.some((tab) => tab.id === id)),
    unmovedTabIds: currentTabs.filter((tab) => tab.windowId !== newWindow.id).map((tab) => tab.id),
    ...(moveError ? { moveError } : {}),
  };
}

async function focusTab({ tabId }) {
  const current = await browser.tabs.get(tabId);
  await browser.windows.update(current.windowId, { focused: true });
  await browser.tabs.update(tabId, { active: true });
  const [tab, window] = await Promise.all([
    browser.tabs.get(tabId),
    browser.windows.get(current.windowId),
  ]);
  return {
    tab: serializeTab(tab),
    windowFocused: Boolean(window.focused),
    focused: Boolean(window.focused && tab.active),
  };
}

const handlers = { listTabs, getTabs, closeTabs, groupTabs, moveTabs, moveTabsToNewWindow, focusTab };

async function handleRequest(message) {
  if (!message?.id || !message?.method) return;
  try {
    const handler = handlers[message.method];
    if (!handler) throw new Error(`Unknown method: ${message.method}`);
    const result = await handler(message.params ?? {});
    port?.postMessage({ id: message.id, result });
  } catch (error) {
    port?.postMessage({ id: message.id, error: { message: error.message } });
  }
}

function scheduleConnect() {
  if (reconnectTimer !== null) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, RECONNECT_DELAY_MS);
}

function connect() {
  if (port || connecting) return;
  connecting = true;
  try {
    const nextPort = browser.runtime.connectNative(HOST_NAME);
    port = nextPort;
    connecting = false;
    state = { connected: true, lastError: null, connectedAt: new Date().toISOString() };
    nextPort.onMessage.addListener(handleRequest);
    nextPort.onDisconnect.addListener(() => {
      const message = browser.runtime.lastError?.message ?? "Native host disconnected";
      if (port !== nextPort) return;
      port = null;
      state = { ...state, connected: false, lastError: message };
      scheduleConnect();
    });
    nextPort.postMessage({ type: "extension_ready", extensionVersion: browser.runtime.getManifest().version });
  } catch (error) {
    connecting = false;
    port = null;
    state = { ...state, connected: false, lastError: error.message };
    scheduleConnect();
  }
}

browser.runtime.onMessage.addListener((message) => {
  if (message?.type === "getStatus") return Promise.resolve(state);
  return undefined;
});

connect();
