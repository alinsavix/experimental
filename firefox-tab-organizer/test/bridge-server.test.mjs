import test from "node:test";
import assert from "node:assert/strict";
import net from "node:net";
import { FirefoxBridge } from "../src/bridge-server.mjs";

function connect(port) {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection({ host: "127.0.0.1", port }, () => resolve(socket));
    socket.once("error", reject);
  });
}

test("bridge authenticates a native host and correlates requests", async (t) => {
  const bridge = new FirefoxBridge({ port: 0, token: "a".repeat(64), requestTimeoutMs: 1000 });
  await bridge.start();
  t.after(() => bridge.stop());
  const port = bridge.server.address().port;
  const socket = await connect(port);
  t.after(() => socket.destroy());
  socket.setEncoding("utf8");
  let buffer = "";
  socket.on("data", (chunk) => {
    buffer += chunk;
    for (;;) {
      const newline = buffer.indexOf("\n");
      if (newline < 0) return;
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      const message = JSON.parse(line);
      if (message.id) socket.write(`${JSON.stringify({ id: message.id, result: { ok: true } })}\n`);
    }
  });
  socket.write(`${JSON.stringify({ type: "hello", role: "firefox-native-host", protocolVersion: 1, token: "a".repeat(64) })}\n`);
  await new Promise((resolve) => bridge.once("connected", resolve));
  assert.deepEqual(await bridge.request("ping"), { ok: true });
});

test("a second bridge relays through the process that owns the shared port", async (t) => {
  const token = "b".repeat(64);
  const primary = new FirefoxBridge({ port: 0, token, requestTimeoutMs: 1000 });
  await primary.start();
  t.after(() => primary.stop());
  const port = primary.server.address().port;

  const secondary = new FirefoxBridge({ port, token, requestTimeoutMs: 1000 });
  await secondary.start();
  t.after(() => secondary.stop());
  assert.equal(secondary.server, null);
  assert.ok(secondary.relaySocket);

  const primaryConnected = new Promise((resolve) => primary.once("connected", resolve));
  const secondaryConnected = new Promise((resolve) => secondary.once("connected", resolve));
  const socket = await connect(port);
  t.after(() => socket.destroy());
  socket.setEncoding("utf8");
  let buffer = "";
  socket.on("data", (chunk) => {
    buffer += chunk;
    for (;;) {
      const newline = buffer.indexOf("\n");
      if (newline < 0) return;
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      const message = JSON.parse(line);
      if (message.id) socket.write(`${JSON.stringify({ id: message.id, result: { relayed: true } })}\n`);
    }
  });
  socket.write(`${JSON.stringify({
    type: "hello",
    role: "firefox-native-host",
    protocolVersion: 1,
    token,
  })}\n`);

  await Promise.all([primaryConnected, secondaryConnected]);
  assert.equal(secondary.connected, true);
  assert.deepEqual(await secondary.request("ping"), { relayed: true });
});
