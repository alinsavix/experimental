import test from "node:test";
import assert from "node:assert/strict";
import { analyzeTabs, canonicalizeUrl, chooseDuplicateClosures } from "../src/url-analysis.mjs";

test("canonicalizeUrl removes fragments and conservative tracking parameters", () => {
  assert.equal(
    canonicalizeUrl("https://example.com/read?utm_source=x&b=2&a=1#section"),
    "https://example.com/read?a=1&b=2",
  );
});

test("analysis separates exact and canonical duplicates", () => {
  const now = Date.UTC(2026, 6, 15);
  const tabs = [
    { id: 1, url: "https://example.com/a", title: "A", lastAccessed: now, active: true },
    { id: 2, url: "https://example.com/a", title: "A", lastAccessed: now - 10, active: false },
    { id: 3, url: "https://example.com/b?utm_source=x", title: "B", lastAccessed: now - 20, active: false },
    { id: 4, url: "https://example.com/b", title: "B", lastAccessed: now - 30, active: false },
  ];
  const result = analyzeTabs(tabs, { now });
  assert.equal(result.exactDuplicateGroups.length, 1);
  assert.equal(result.canonicalDuplicateGroups.length, 1);
  assert.deepEqual(chooseDuplicateClosures(result).sort(), [2, 4]);
});

test("stale candidates exclude active, pinned, and audible tabs", () => {
  const now = Date.UTC(2026, 6, 15);
  const old = now - 60 * 24 * 60 * 60 * 1000;
  const result = analyzeTabs([
    { id: 1, url: "https://example.com/1", lastAccessed: old },
    { id: 2, url: "https://example.com/2", lastAccessed: old, pinned: true },
    { id: 3, url: "https://example.com/3", lastAccessed: old, active: true },
    { id: 4, url: "https://example.com/4", lastAccessed: old, audible: true },
  ], { staleDays: 30, now });
  assert.deepEqual(result.staleCandidates.map((tab) => tab.id), [1]);
});
