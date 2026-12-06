import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { FirefoxBridge } from "../src/bridge-server.mjs";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

async function unusedPort() {
  const server = net.createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
}

function nativeFrame(message) {
  const payload = Buffer.from(JSON.stringify(message));
  const header = Buffer.alloc(4);
  header.writeUInt32LE(payload.length);
  return Buffer.concat([header, payload]);
}

function readOneNativeMessage(stream) {
  return new Promise((resolve, reject) => {
    let buffer = Buffer.alloc(0);
    function onData(chunk) {
      buffer = Buffer.concat([buffer, chunk]);
      if (buffer.length < 4) return;
      const length = buffer.readUInt32LE(0);
      if (buffer.length < 4 + length) return;
      stream.off("data", onData);
      resolve(JSON.parse(buffer.subarray(4, 4 + length).toString("utf8")));
    }
    stream.on("data", onData);
    stream.once("error", reject);
  });
}

test("native host forwards length-prefixed Firefox messages to the authenticated bridge", async (t) => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "firefox-native-host-"));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  const configPath = path.join(directory, "config.json");
  const config = { port: await unusedPort(), token: "c".repeat(64) };
  await fs.writeFile(configPath, JSON.stringify(config));

  const bridge = new FirefoxBridge({ ...config, requestTimeoutMs: 2000 });
  await bridge.start();
  t.after(() => bridge.stop());

  const host = spawn(process.execPath, [path.join(projectRoot, "native-host", "host.mjs")], {
    env: { ...process.env, FIREFOX_TAB_ORGANIZER_CONFIG: configPath },
    stdio: ["pipe", "pipe", "pipe"],
  });
  t.after(() => host.kill());
  await new Promise((resolve) => bridge.once("connected", resolve));

  const forwarded = readOneNativeMessage(host.stdout);
  const request = bridge.request("listTabs", { includePrivate: false });
  const nativeRequest = await forwarded;
  assert.equal(nativeRequest.method, "listTabs");
  host.stdin.write(nativeFrame({ id: nativeRequest.id, result: { tabs: [{ id: 42 }] } }));
  assert.deepEqual(await request, { tabs: [{ id: 42 }] });
});
