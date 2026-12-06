import { randomUUID } from "node:crypto";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { FirefoxBridge } from "./bridge-server.mjs";
import { loadRuntimeConfig } from "./config.mjs";
import { snapshotDirectory } from "./paths.mjs";
import { inspectFirefoxConnection } from "./preflight.mjs";
import { SnapshotStore } from "./snapshot-store.mjs";
import { analyzeTabs, chooseDuplicateClosures } from "./url-analysis.mjs";

const runtime = loadRuntimeConfig();
const bridge = new FirefoxBridge(runtime);
const snapshots = new SnapshotStore(snapshotDirectory());
const plans = new Map();

function jsonResult(value) {
  return {
    content: [{ type: "text", text: JSON.stringify(value, null, 2) }],
    structuredContent: value,
  };
}

function prunePlans() {
  const now = Date.now();
  for (const [id, plan] of plans) {
    if (plan.expiresAt <= now) plans.delete(id);
  }
}

async function fetchTabs(tabIds) {
  const result = await bridge.request("getTabs", { tabIds });
  return result.tabs;
}

async function createClosePlan(tabIds, reason, { includeActive = false } = {}) {
  prunePlans();
  const uniqueIds = [...new Set(tabIds)];
  if (!uniqueIds.length) throw new Error("At least one tab id is required");
  const tabs = await fetchTabs(uniqueIds);
  const missing = uniqueIds.filter((id) => !tabs.some((tab) => tab.id === id));
  if (missing.length) throw new Error(`Tabs no longer exist: ${missing.join(", ")}`);

  const activeTabs = tabs.filter((tab) => tab.active && !tab.pinned && !tab.audible && !tab.incognito);
  const protectedTabs = tabs.filter(
    (tab) => tab.pinned || tab.audible || tab.incognito || (tab.active && !includeActive),
  );
  const closableTabs = tabs.filter(
    (tab) => !tab.pinned && !tab.audible && !tab.incognito && (includeActive || !tab.active),
  );
  const includedActiveTabs = includeActive ? activeTabs : [];
  // Explicit approval covers the selected tabs even if focus changes during review.
  const requiresActiveConfirmation = includeActive;
  const confirmationRequired = requiresActiveConfirmation
    ? "APPLY APPROVED CLOSE PLAN INCLUDING ACTIVE TABS"
    : "APPLY APPROVED CLOSE PLAN";
  const snapshot = await snapshots.save("close-plan", tabs.filter((tab) => !tab.incognito), { reason });
  const planId = randomUUID();
  const expiresAt = Date.now() + 10 * 60 * 1000;
  plans.set(planId, {
    planId,
    reason,
    requestedIds: uniqueIds,
    closableIds: closableTabs.map((tab) => tab.id),
    protectedIds: protectedTabs.map((tab) => tab.id),
    includeActive,
    requiresActiveConfirmation,
    confirmationRequired,
    fingerprint: new Map(tabs.map((tab) => [tab.id, `${tab.url}\n${tab.title}`])),
    snapshot,
    expiresAt,
  });

  return {
    planId,
    expiresAt: new Date(expiresAt).toISOString(),
    reason,
    snapshot,
    closableTabs,
    protectedTabs,
    includedActiveTabs,
    includeActive,
    requiresActiveConfirmation,
    confirmationRequired,
    note: requiresActiveConfirmation
      ? "This plan permits active-tab closure for the listed closable tabs, including tabs activated during review. Apply only after the user explicitly approves that selection, using confirmationRequired. Existing explicit approval is sufficient. Pinned, audible, and private tabs remain excluded."
      : "Pinned, active, audible, and private tabs are excluded. Call tabs_apply_close only after the user approves this exact plan.",
  };
}

const server = new McpServer({ name: "firefox-tab-organizer", version: "0.1.0" });

server.registerTool(
  "firefox_status",
  {
    title: "Firefox tab connection status",
    description: "Check the Firefox connection and diagnose native-host installation problems.",
    inputSchema: {},
    annotations: { readOnlyHint: true, destructiveHint: false },
  },
  async () => jsonResult(inspectFirefoxConnection({ connected: bridge.connected })),
);

server.registerTool(
  "tabs_list",
  {
    title: "List Firefox tabs",
    description: "List open Firefox tabs, windows, tab groups, and supported capabilities.",
    inputSchema: {
      windowId: z.number().int().optional().describe("Only return tabs in this Firefox window."),
      includePrivate: z.boolean().default(false).describe("Include private-window tabs."),
    },
    annotations: { readOnlyHint: true, destructiveHint: false },
  },
  async ({ windowId, includePrivate }) =>
    jsonResult(await bridge.request("listTabs", { windowId, includePrivate })),
);

server.registerTool(
  "tabs_analyze",
  {
    title: "Analyze Firefox tabs",
    description: "Find exact duplicates, conservative near-duplicates, and old inactive tabs without changing Firefox.",
    inputSchema: {
      staleDays: z.number().int().min(1).max(3650).default(30),
      includePrivate: z.boolean().default(false),
    },
    annotations: { readOnlyHint: true, destructiveHint: false },
  },
  async ({ staleDays, includePrivate }) => {
    const inventory = await bridge.request("listTabs", { includePrivate });
    return jsonResult(analyzeTabs(inventory.tabs, { staleDays }));
  },
);

server.registerTool(
  "tabs_plan_duplicate_cleanup",
  {
    title: "Plan duplicate-tab cleanup",
    description: "Create a reviewable, expiring close plan for safe duplicate tabs. Does not close anything.",
    inputSchema: {
      includeCanonicalMatches: z.boolean().default(false).describe("Also include URLs that differ only by fragments or known tracking parameters."),
    },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async ({ includeCanonicalMatches }) => {
    const inventory = await bridge.request("listTabs", { includePrivate: false });
    const analysis = analyzeTabs(inventory.tabs);
    const selectedAnalysis = includeCanonicalMatches
      ? analysis
      : { ...analysis, canonicalDuplicateGroups: [] };
    const tabIds = chooseDuplicateClosures(selectedAnalysis);
    if (!tabIds.length) return jsonResult({ planCreated: false, reason: "No safely closable duplicates found." });
    return jsonResult(await createClosePlan(tabIds, includeCanonicalMatches ? "exact and canonical duplicates" : "exact duplicates"));
  },
);

server.registerTool(
  "tabs_plan_close",
  {
    title: "Plan Firefox tab closure",
    description: "Create a reviewable, expiring close plan and recovery snapshot. Set includeActive for explicitly approved active-tab closure. Does not close anything.",
    inputSchema: {
      tabIds: z.array(z.number().int()).min(1),
      reason: z.string().min(1).max(500),
      includeActive: z.boolean().default(false).describe(
        "Allow the selected tabs to close even if active at planning or application. Use only with explicit user approval of that selection; use the returned confirmationRequired when applying.",
      ),
    },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async ({ tabIds, reason, includeActive }) =>
    jsonResult(await createClosePlan(tabIds, reason, { includeActive })),
);

server.registerTool(
  "tabs_apply_close",
  {
    title: "Apply approved Firefox tab closure",
    description: "DESTRUCTIVE: close tabs from an unexpired reviewed plan. Plans opting into active-tab closure require the exact confirmationRequired returned by tabs_plan_close.",
    inputSchema: {
      planId: z.string().uuid(),
      confirmation: z.union([
        z.literal("APPLY APPROVED CLOSE PLAN"),
        z.literal("APPLY APPROVED CLOSE PLAN INCLUDING ACTIVE TABS"),
      ]),
    },
    annotations: { readOnlyHint: false, destructiveHint: true },
  },
  async ({ planId, confirmation }) => {
    prunePlans();
    const plan = plans.get(planId);
    if (!plan) throw new Error("Close plan is missing or expired. Create and review a new plan.");
    if (confirmation !== plan.confirmationRequired) {
      throw new Error(`This close plan requires the exact confirmation string ${plan.confirmationRequired}.`);
    }
    const currentTabs = await fetchTabs(plan.closableIds);
    const changed = currentTabs.filter(
      (tab) =>
        plan.fingerprint.get(tab.id) !== `${tab.url}\n${tab.title}` ||
        tab.pinned ||
        tab.audible ||
        tab.incognito ||
        (tab.active && !plan.includeActive),
    );
    const safeIds = currentTabs
      .filter((tab) => !changed.some((candidate) => candidate.id === tab.id))
      .map((tab) => tab.id);
    const result = await bridge.request("closeTabs", {
      tabIds: safeIds,
      allowPinned: false,
      allowActive: plan.requiresActiveConfirmation,
      allowAudible: false,
    });
    plans.delete(planId);
    return jsonResult({
      ...result,
      skippedChangedOrProtected: changed,
      snapshot: plan.snapshot,
    });
  },
);

server.registerTool(
  "tabs_group",
  {
    title: "Group Firefox tabs",
    description: "Put unpinned tabs into a named Firefox tab group. Fails safely if grouping is unsupported.",
    inputSchema: {
      tabIds: z.array(z.number().int()).min(1),
      title: z.string().min(1).max(100),
      color: z.enum(["blue", "red", "yellow", "green", "pink", "purple", "cyan", "orange", "grey"]).optional(),
      collapsed: z.boolean().default(false),
    },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async (params) => jsonResult(await bridge.request("groupTabs", params)),
);

server.registerTool(
  "tabs_move",
  {
    title: "Move Firefox tabs",
    description: "Move tabs to an index and optionally another existing Firefox window.",
    inputSchema: {
      tabIds: z.array(z.number().int()).min(1),
      index: z.number().int().min(-1),
      windowId: z.number().int().optional(),
    },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async (params) => jsonResult(await bridge.request("moveTabs", params)),
);

server.registerTool(
  "tabs_move_to_new_window",
  {
    title: "Move Firefox tabs to a new window",
    description: "Open a normal Firefox window with the selected tabs. Pinned tabs appear first. Returns the new window ID and any tabs that could not move.",
    inputSchema: {
      tabIds: z.array(z.number().int()).min(1),
    },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async (params) => jsonResult(await bridge.request("moveTabsToNewWindow", params)),
);

server.registerTool(
  "tabs_focus",
  {
    title: "Focus a Firefox tab",
    description: "Activate a tab and focus its Firefox window.",
    inputSchema: { tabId: z.number().int() },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async (params) => jsonResult(await bridge.request("focusTab", params)),
);

server.registerTool(
  "tabs_snapshot",
  {
    title: "Snapshot Firefox tabs",
    description: "Save a recovery JSON file for all current non-private Firefox tabs.",
    inputSchema: { label: z.string().max(200).default("manual snapshot") },
    annotations: { readOnlyHint: false, destructiveHint: false },
  },
  async ({ label }) => {
    const inventory = await bridge.request("listTabs", { includePrivate: false });
    return jsonResult(await snapshots.save("manual", inventory.tabs, { label }));
  },
);

bridge.on("socketError", (error) => console.error(`[firefox-tabs] bridge socket: ${error.message}`));
await bridge.start();
console.error(`[firefox-tabs] waiting for Firefox native host on 127.0.0.1:${runtime.port}`);
await server.connect(new StdioServerTransport());
