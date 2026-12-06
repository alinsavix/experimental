import net from "node:net";
import { EventEmitter } from "node:events";
import { randomUUID } from "node:crypto";

const MAX_LINE_BYTES = 16 * 1024 * 1024;
const BRIDGE_RETRY_DELAY_MS = 1000;
// The signed extension retries its native connection every three seconds.
const FIREFOX_CONNECT_TIMEOUT_MS = 5000;

function attachJsonLineReader(socket, onMessage) {
  socket.setEncoding("utf8");
  socket.setNoDelay(true);
  let buffer = "";

  socket.on("data", (chunk) => {
    buffer += chunk;
    if (Buffer.byteLength(buffer) > MAX_LINE_BYTES) {
      socket.destroy(new Error("Bridge message exceeds size limit"));
      return;
    }

    for (;;) {
      const newline = buffer.indexOf("\n");
      if (newline < 0) break;
      const line = buffer.slice(0, newline);
      buffer = buffer.slice(newline + 1);
      if (!line.trim()) continue;
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        socket.destroy(new Error("Invalid bridge JSON"));
        return;
      }
      onMessage(message);
    }
  });
}

export class FirefoxBridge extends EventEmitter {
  constructor({ port, token, host = "127.0.0.1", requestTimeoutMs = 15_000 }) {
    super();
    this.port = port;
    this.token = token;
    this.host = host;
    this.requestTimeoutMs = requestTimeoutMs;
    this.server = null;
    this.socket = null;
    this.relaySocket = null;
    this.relayConnected = false;
    this.relaySockets = new Set();
    this.pending = new Map();
    this.starting = null;
    this.stopping = null;
    this.recoveryTimer = null;
    this.waitingForFirefox = null;
  }

  async start() {
    if (this.stopping) throw new Error("Firefox bridge is stopping");
    if (this.starting) return this.starting;
    if (this.server || this.relaySocket) return;
    this.starting = this.#openBridge();
    try {
      await this.starting;
    } finally {
      this.starting = null;
    }
  }

  async stop() {
    if (this.stopping) return this.stopping;
    this.stopping = Promise.resolve().then(() => this.#closeBridge());
    try {
      await this.stopping;
    } finally {
      this.stopping = null;
    }
  }

  get connected() {
    if (this.relaySocket) return !this.relaySocket.destroyed && this.relayConnected;
    return Boolean(this.socket && !this.socket.destroyed && this.socket.authenticated);
  }

  async request(method, params = {}) {
    await this.start();
    await this.#waitForFirefox();
    if (this.stopping) throw new Error("Firefox bridge is stopping");
    if (!this.connected) throw new Error("Firefox disconnected before the request was sent");

    const id = randomUUID();
    const message = this.relaySocket
      ? { type: "bridge_request", id, method, params }
      : { id, method, params };
    const socket = this.relaySocket ?? this.socket;
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Firefox request timed out: ${method}`));
      }, this.requestTimeoutMs);
      this.pending.set(id, { resolve, reject, timeout });
      socket.write(`${JSON.stringify(message)}\n`, (error) => {
        if (!error) return;
        clearTimeout(timeout);
        this.pending.delete(id);
        reject(error);
      });
    });
  }

  async #openBridge() {
    const server = net.createServer((socket) => this.#accept(socket));
    try {
      await new Promise((resolve, reject) => {
        server.once("error", reject);
        server.listen(this.port, this.host, () => {
          server.off("error", reject);
          resolve();
        });
      });
      this.server = server;
    } catch (error) {
      server.close();
      if (error?.code !== "EADDRINUSE") throw error;
      await this.#connectRelay(error);
    }
  }

  async #closeBridge() {
    const error = new Error("Firefox bridge stopped");
    clearTimeout(this.recoveryTimer);
    this.recoveryTimer = null;
    this.emit("stopped");
    await this.starting?.catch(() => {});

    const relaySocket = this.relaySocket;
    this.relaySocket = null;
    this.relayConnected = false;
    if (relaySocket && !relaySocket.destroyed) relaySocket.destroy();

    this.#disconnectNative(error);
    for (const socket of this.relaySockets) socket.destroy();
    this.relaySockets.clear();
    this.#rejectPending(error);

    if (this.server) {
      const server = this.server;
      this.server = null;
      await new Promise((resolve) => server.close(resolve));
    }
  }

  async #waitForFirefox() {
    if (this.stopping) throw new Error("Firefox bridge is stopping");
    if (this.connected) return;
    if (this.waitingForFirefox) return this.waitingForFirefox;
    this.waitingForFirefox = new Promise((resolve, reject) => {
      const connected = () => finish();
      const stopped = () => finish(new Error("Firefox bridge stopped"));
      const timeout = setTimeout(() => {
        finish(new Error(
          "Firefox did not connect within five seconds. Keep Firefox open and check that the Tab Organizer extension is enabled.",
        ));
      }, FIREFOX_CONNECT_TIMEOUT_MS);
      const finish = (error) => {
        clearTimeout(timeout);
        this.off("connected", connected);
        this.off("stopped", stopped);
        if (error) reject(error);
        else resolve();
      };
      this.once("connected", connected);
      this.once("stopped", stopped);
    }).finally(() => {
      this.waitingForFirefox = null;
    });
    return this.waitingForFirefox;
  }

  #scheduleRecovery(delay = 0) {
    if (this.stopping || this.recoveryTimer !== null) return;
    this.recoveryTimer = setTimeout(async () => {
      this.recoveryTimer = null;
      try {
        await this.start();
      } catch (error) {
        if (this.stopping) return;
        this.emit("socketError", new Error(`Could not recover the Firefox bridge on port ${this.port}: ${error.message}`));
        this.#scheduleRecovery(BRIDGE_RETRY_DELAY_MS);
      }
    }, delay);
  }

  #accept(socket) {
    socket.authenticated = false;
    socket.role = null;
    attachJsonLineReader(socket, (message) => this.#onMessage(socket, message));

    socket.on("error", (error) => this.emit("socketError", error));
    socket.on("close", () => {
      if (socket.role === "mcp-client") this.relaySockets.delete(socket);
      if (this.socket === socket) this.#disconnectNative(new Error("Firefox disconnected"));
    });
  }

  #onMessage(socket, message) {
    if (!socket.authenticated) {
      if (
        message?.type !== "hello" ||
        message?.protocolVersion !== 1 ||
        message?.token !== this.token ||
        !["firefox-native-host", "mcp-client"].includes(message?.role)
      ) {
        socket.destroy(new Error("Bridge authentication failed"));
        return;
      }

      socket.authenticated = true;
      socket.role = message.role;
      if (message.role === "mcp-client") {
        this.relaySockets.add(socket);
        socket.write(`${JSON.stringify({
          type: "hello_ack",
          role: "mcp-client",
          protocolVersion: 1,
          connected: this.connected,
        })}\n`);
      } else {
        if (this.socket && this.socket !== socket) this.socket.destroy();
        this.socket = socket;
        socket.write(`${JSON.stringify({
          type: "hello_ack",
          role: "firefox-native-host",
          protocolVersion: 1,
        })}\n`);
        this.#broadcastStatus(true);
        this.emit("connected");
      }
      return;
    }

    if (socket.role === "mcp-client") {
      this.#onClientMessage(socket, message);
      return;
    }

    if (message?.type === "extension_ready") {
      this.emit("extensionReady", message);
      return;
    }

    if (!message?.id) return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    clearTimeout(pending.timeout);
    this.pending.delete(message.id);
    if (message.error) pending.reject(new Error(message.error.message ?? "Firefox request failed"));
    else pending.resolve(message.result);
  }

  #onClientMessage(socket, message) {
    if (message?.type !== "bridge_request" || !message.id || !message.method) return;
    this.request(message.method, message.params ?? {}).then(
      (result) => {
        if (!socket.destroyed) {
          socket.write(`${JSON.stringify({ type: "bridge_response", id: message.id, result })}\n`);
        }
      },
      (error) => {
        if (!socket.destroyed) {
          socket.write(`${JSON.stringify({
            type: "bridge_response",
            id: message.id,
            error: { message: error.message },
          })}\n`);
        }
      },
    );
  }

  async #connectRelay(portError) {
    await new Promise((resolve, reject) => {
      const socket = net.createConnection({ host: this.host, port: this.port });
      this.relaySocket = socket;
      let acknowledged = false;
      let settled = false;
      const timeout = setTimeout(() => {
        fail(new Error(`Port ${this.port} is occupied by an incompatible process`, { cause: portError }));
      }, 3000);

      const fail = (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        if (this.relaySocket === socket) this.relaySocket = null;
        socket.destroy();
        reject(error);
      };

      socket.on("connect", () => {
        socket.write(`${JSON.stringify({
          type: "hello",
          role: "mcp-client",
          protocolVersion: 1,
          token: this.token,
        })}\n`);
      });
      attachJsonLineReader(socket, (message) => {
        if (!acknowledged) {
          if (
            message?.type !== "hello_ack" ||
            message?.role !== "mcp-client" ||
            message?.protocolVersion !== 1
          ) {
            fail(new Error(`Port ${this.port} is occupied by an incompatible process`, { cause: portError }));
            return;
          }
          acknowledged = true;
          settled = true;
          clearTimeout(timeout);
          socket.authenticated = true;
          this.relayConnected = Boolean(message.connected);
          resolve();
          if (this.relayConnected) this.emit("connected");
          return;
        }
        this.#onRelayMessage(message);
      });
      socket.on("error", (error) => {
        if (!acknowledged) fail(error);
        else this.emit("socketError", error);
      });
      socket.on("close", () => {
        if (!acknowledged) {
          fail(new Error(`Port ${this.port} is occupied by an incompatible process`, { cause: portError }));
          return;
        }
        if (this.relaySocket !== socket) return;
        const wasConnected = this.relayConnected;
        this.relaySocket = null;
        this.relayConnected = false;
        this.#rejectPending(new Error("Shared Firefox bridge disconnected"));
        this.#scheduleRecovery();
        if (wasConnected) this.emit("disconnected");
      });
    });
  }

  #onRelayMessage(message) {
    if (message?.type === "bridge_status") {
      const wasConnected = this.relayConnected;
      this.relayConnected = Boolean(message.connected);
      if (!wasConnected && this.relayConnected) this.emit("connected");
      if (wasConnected && !this.relayConnected) this.emit("disconnected");
      return;
    }
    if (message?.type !== "bridge_response" || !message.id) return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    clearTimeout(pending.timeout);
    this.pending.delete(message.id);
    if (message.error) pending.reject(new Error(message.error.message ?? "Firefox request failed"));
    else pending.resolve(message.result);
  }

  #broadcastStatus(connected) {
    const message = `${JSON.stringify({ type: "bridge_status", connected })}\n`;
    for (const socket of this.relaySockets) {
      if (!socket.destroyed) socket.write(message);
    }
  }

  #disconnectNative(error) {
    const socket = this.socket;
    const wasConnected = Boolean(socket?.authenticated);
    this.socket = null;
    if (socket && !socket.destroyed) socket.destroy();
    this.#rejectPending(error);
    if (wasConnected) {
      this.#broadcastStatus(false);
      this.emit("disconnected");
    }
  }

  #rejectPending(error) {
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timeout);
      pending.reject(error);
    }
    this.pending.clear();
  }
}
