import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { SnapshotStore } from "../src/snapshot-store.mjs";

test("snapshot store writes and reloads a recovery snapshot", async (t) => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "firefox-tabs-"));
  t.after(() => fs.rm(directory, { recursive: true, force: true }));
  const store = new SnapshotStore(directory);
  const saved = await store.save("test", [{ id: 1, url: "https://example.com" }], { reason: "test" });
  const loaded = await store.load(saved.id);
  assert.equal(loaded.tabs[0].url, "https://example.com");
  assert.equal(loaded.metadata.reason, "test");
});

test("snapshot store rejects path traversal", async () => {
  const store = new SnapshotStore(os.tmpdir());
  await assert.rejects(() => store.load("../secret"), /Invalid snapshot id/);
});
