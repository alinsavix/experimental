const TRACKING_PARAMS = new Set([
  "fbclid",
  "gclid",
  "dclid",
  "msclkid",
  "mc_cid",
  "mc_eid",
  "igshid",
  "vero_conv",
  "vero_id",
  "_hsenc",
  "_hsmi",
]);

function isTrackingParam(name) {
  const lower = name.toLowerCase();
  return lower.startsWith("utm_") || TRACKING_PARAMS.has(lower);
}

export function canonicalizeUrl(rawUrl) {
  if (!rawUrl) return "";

  try {
    const url = new URL(rawUrl);
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return rawUrl;
    }

    url.hash = "";
    for (const key of [...url.searchParams.keys()]) {
      if (isTrackingParam(key)) url.searchParams.delete(key);
    }
    url.searchParams.sort();
    return url.href;
  } catch {
    return rawUrl;
  }
}

function groupBy(tabs, keyFn) {
  const groups = new Map();
  for (const tab of tabs) {
    const key = keyFn(tab);
    if (!key) continue;
    const group = groups.get(key) ?? [];
    group.push(tab);
    groups.set(key, group);
  }
  return [...groups.entries()]
    .filter(([, group]) => group.length > 1)
    .map(([key, group]) => ({ key, tabs: group }));
}

function compactTab(tab) {
  return {
    id: tab.id,
    windowId: tab.windowId,
    index: tab.index,
    title: tab.title ?? "",
    url: tab.url ?? "",
    active: Boolean(tab.active),
    pinned: Boolean(tab.pinned),
    audible: Boolean(tab.audible),
    discarded: Boolean(tab.discarded),
    lastAccessed: tab.lastAccessed ?? null,
    groupId: tab.groupId ?? -1,
  };
}

export function analyzeTabs(tabs, { staleDays = 30, now = Date.now() } = {}) {
  const eligible = tabs.filter((tab) => tab.url && !tab.url.startsWith("about:"));
  const exactGroups = groupBy(eligible, (tab) => tab.url);
  const exactKeys = new Set(exactGroups.map((group) => group.key));
  const canonicalGroups = groupBy(eligible, (tab) => canonicalizeUrl(tab.url))
    .filter((group) => !exactKeys.has(group.key));

  const cutoff = now - staleDays * 24 * 60 * 60 * 1000;
  const staleCandidates = eligible
    .filter((tab) =>
      !tab.active &&
      !tab.pinned &&
      !tab.audible &&
      Number.isFinite(tab.lastAccessed) &&
      tab.lastAccessed < cutoff,
    )
    .sort((a, b) => a.lastAccessed - b.lastAccessed)
    .map(compactTab);

  return {
    totalTabs: tabs.length,
    exactDuplicateGroups: exactGroups.map((group) => ({
      url: group.key,
      tabs: group.tabs.map(compactTab),
    })),
    canonicalDuplicateGroups: canonicalGroups.map((group) => ({
      canonicalUrl: group.key,
      tabs: group.tabs.map(compactTab),
    })),
    staleDays,
    staleCandidates,
  };
}

export function chooseDuplicateClosures(analysis) {
  const chosen = new Set();
  for (const group of [
    ...analysis.exactDuplicateGroups,
    ...analysis.canonicalDuplicateGroups,
  ]) {
    const ranked = [...group.tabs].sort((a, b) => {
      const protectionA = Number(a.pinned) * 8 + Number(a.active) * 4 + Number(a.audible) * 2;
      const protectionB = Number(b.pinned) * 8 + Number(b.active) * 4 + Number(b.audible) * 2;
      if (protectionA !== protectionB) return protectionB - protectionA;
      return (b.lastAccessed ?? 0) - (a.lastAccessed ?? 0);
    });
    for (const tab of ranked.slice(1)) {
      if (!tab.pinned && !tab.active && !tab.audible) chosen.add(tab.id);
    }
  }
  return [...chosen];
}
