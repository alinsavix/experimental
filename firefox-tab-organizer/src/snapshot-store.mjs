import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";

export class SnapshotStore {
  constructor(directory) {
    this.directory = directory;
  }

  async save(kind, tabs, metadata = {}) {
    await fs.mkdir(this.directory, { recursive: true });
    const timestamp = new Date().toISOString();
    const id = `${timestamp.replaceAll(":", "-").replace(".", "-")}-${randomUUID().slice(0, 8)}`;
    const snapshot = {
      schemaVersion: 1,
      id,
      kind,
      createdAt: timestamp,
      metadata,
      tabs,
    };
    const filePath = path.join(this.directory, `${id}.json`);
    await fs.writeFile(filePath, `${JSON.stringify(snapshot, null, 2)}\n`, {
      encoding: "utf8",
      flag: "wx",
    });
    return { id, filePath, count: tabs.length };
  }

  async load(id) {
    if (!/^[\w.-]+$/.test(id)) throw new Error("Invalid snapshot id");
    const filePath = path.join(this.directory, `${id}.json`);
    const resolved = path.resolve(filePath);
    const root = `${path.resolve(this.directory)}${path.sep}`;
    if (!resolved.startsWith(root)) throw new Error("Snapshot path is outside the snapshot directory");
    return JSON.parse(await fs.readFile(resolved, "utf8"));
  }
}
