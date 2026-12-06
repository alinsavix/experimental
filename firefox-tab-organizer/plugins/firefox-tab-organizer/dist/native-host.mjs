// native-host/host.mjs
import net from "node:net";

// src/config.mjs
import fs from "node:fs";
import path2 from "node:path";
import { fileURLToPath } from "node:url";

// src/paths.mjs
import os from "node:os";
import path from "node:path";
function userDataDirectory({ platform = process.platform, env = process.env, home = os.homedir() } = {}) {
  if (env.FIREFOX_TAB_ORGANIZER_DATA_DIR) return path.resolve(env.FIREFOX_TAB_ORGANIZER_DATA_DIR);
  if (platform === "win32") {
    return path.join(env.LOCALAPPDATA || path.join(home, "AppData", "Local"), "Lupine", "FirefoxTabOrganizer");
  }
  if (platform === "darwin") {
    return path.join(home, "Library", "Application Support", "Lupine", "FirefoxTabOrganizer");
  }
  return path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "lupine", "firefox-tab-organizer");
}
function runtimeConfigPath(options = {}) {
  const env = options.env ?? process.env;
  return path.resolve(env.FIREFOX_TAB_ORGANIZER_CONFIG || path.join(userDataDirectory(options), "config.json"));
}

// src/config.mjs
var projectRoot = path2.resolve(path2.dirname(fileURLToPath(import.meta.url)), "..");
function loadRuntimeConfig() {
  const configPath = runtimeConfigPath();
  let config;
  try {
    config = JSON.parse(fs.readFileSync(configPath, "utf8"));
  } catch (error) {
    throw new Error(`Cannot read runtime config at ${configPath}. Run npm run install:native-host first.`, {
      cause: error
    });
  }
  if (!Number.isInteger(config.port) || typeof config.token !== "string" || config.token.length < 32) {
    throw new Error(`Runtime config at ${configPath} is invalid`);
  }
  return { ...config, configPath };
}

// native-host/host.mjs
var MAX_NATIVE_MESSAGE = 16 * 1024 * 1024;
var runtime = loadRuntimeConfig();
var nativeBuffer = Buffer.alloc(0);
var socketBuffer = "";
var acknowledged = false;
var pendingNativeMessages = [];
var socket = net.createConnection({ host: "127.0.0.1", port: runtime.port });
socket.setEncoding("utf8");
socket.setNoDelay(true);
function sendSocket(message) {
  if (!socket.destroyed) socket.write(`${JSON.stringify(message)}
`);
}
function sendNative(message) {
  const payload = Buffer.from(JSON.stringify(message), "utf8");
  if (payload.length > MAX_NATIVE_MESSAGE) throw new Error("Native message exceeds size limit");
  const header = Buffer.alloc(4);
  header.writeUInt32LE(payload.length, 0);
  process.stdout.write(Buffer.concat([header, payload]));
}
socket.on("connect", () => {
  sendSocket({
    type: "hello",
    role: "firefox-native-host",
    protocolVersion: 1,
    token: runtime.token
  });
});
socket.on("data", (chunk) => {
  socketBuffer += chunk;
  for (; ; ) {
    const newline = socketBuffer.indexOf("\n");
    if (newline < 0) break;
    const line = socketBuffer.slice(0, newline);
    socketBuffer = socketBuffer.slice(newline + 1);
    if (!line.trim()) continue;
    const message = JSON.parse(line);
    if (message.type === "hello_ack") {
      acknowledged = true;
      for (const pending of pendingNativeMessages.splice(0)) sendSocket(pending);
      continue;
    }
    if (acknowledged) sendNative(message);
  }
});
process.stdin.on("data", (chunk) => {
  nativeBuffer = Buffer.concat([nativeBuffer, chunk]);
  for (; ; ) {
    if (nativeBuffer.length < 4) return;
    const length = nativeBuffer.readUInt32LE(0);
    if (length > MAX_NATIVE_MESSAGE) throw new Error("Native message exceeds size limit");
    if (nativeBuffer.length < 4 + length) return;
    const payload = nativeBuffer.subarray(4, 4 + length);
    nativeBuffer = nativeBuffer.subarray(4 + length);
    const message = JSON.parse(payload.toString("utf8"));
    if (acknowledged) sendSocket(message);
    else pendingNativeMessages.push(message);
  }
});
process.stdin.resume();
process.stdin.on("end", () => process.exit(0));
socket.on("close", () => process.exit(0));
socket.on("error", (error) => {
  process.stderr.write(`[firefox-tab-organizer] ${error.message}
`);
  process.exit(1);
});
