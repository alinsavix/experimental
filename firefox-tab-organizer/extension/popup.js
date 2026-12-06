"use strict";

const status = document.querySelector("#status");
const detail = document.querySelector("#detail");

browser.runtime.sendMessage({ type: "getStatus" }).then((state) => {
  status.textContent = state.connected ? "Connected to local bridge" : "Not connected";
  status.className = state.connected ? "ok" : "bad";
  detail.textContent = state.connected
    ? `Connected at ${state.connectedAt}`
    : (state.lastError ?? "Start Codex with the Firefox tabs MCP server, then retry.");
});
