import net from "node:net";
import { loadRuntimeConfig } from "../src/config.mjs";

const MAX_NATIVE_MESSAGE = 16 * 1024 * 1024;
const runtime = loadRuntimeConfig();
let nativeBuffer = Buffer.alloc(0);
let socketBuffer = "";
let acknowledged = false;
const pendingNativeMessages = [];

const socket = net.createConnection({ host: "127.0.0.1", port: runtime.port });
socket.setEncoding("utf8");
socket.setNoDelay(true);

function sendSocket(message) {
  if (!socket.destroyed) socket.write(`${JSON.stringify(message)}\n`);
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
    token: runtime.token,
  });
});

socket.on("data", (chunk) => {
  socketBuffer += chunk;
  for (;;) {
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
  for (;;) {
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
  process.stderr.write(`[firefox-tab-organizer] ${error.message}\n`);
  process.exit(1);
});
