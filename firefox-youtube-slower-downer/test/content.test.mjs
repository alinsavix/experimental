import assert from "node:assert/strict";
import fs from "node:fs/promises";
import vm from "node:vm";
import test from "node:test";

const source = await fs.readFile(new URL("../extension/content.js", import.meta.url), "utf8");

test("Space toggles once and never reaches YouTube, including the initial press", () => {
  const page = createPage();
  page.send("keydown");
  assert.equal(page.video.pauseCalls, 1);
  assert.equal(page.video.paused, true);
  for (let i = 0; i < 10; i++) page.send("keydown", { repeat: true });
  page.send("keyup");
  assert.equal(page.video.pauseCalls, 1);
  assert.equal(page.forwarded.length, 0);
  page.send("keydown");
  page.send("keyup");
  assert.equal(page.video.playCalls, 1);
});

test("typing, interactive controls, and modified shortcuts keep their Space events", () => {
  for (const target of [
    new Element("input"),
    new Element("textarea"),
    new Element("select"),
    new Element("button"),
    new Element("a", { href: "/watch" }),
    new Element("span", { contenteditable: "true" }),
    new Element("span", { role: "slider" }),
    new Element("span", {}, new Element("button")),
    new Element("span", {}, new Element("div", { contenteditable: "true" })),
  ]) {
    const page = createPage();
    assert.equal(page.send("keydown", { target }).defaultPrevented, false);
    assert.equal(page.send("keydown", { target, repeat: true }).defaultPrevented, false);
    assert.equal(page.video.pauseCalls, 0);
  }
  for (const modifier of ["altKey", "ctrlKey", "metaKey", "shiftKey"]) {
    const page = createPage();
    assert.equal(page.send("keydown", { [modifier]: true }).defaultPrevented, false);
  }
});

test("Space is left alone without a video, as are unrelated keys", () => {
  const page = createPage();
  assert.equal(page.send("keydown", { code: "KeyK" }).defaultPrevented, false);
  page.document.querySelector = () => null;
  assert.equal(page.send("keydown").defaultPrevented, false);
  assert.equal(page.video.pauseCalls, 0);
});

test("a repeat after lost focus cannot toggle playback", () => {
  const page = createPage();
  page.send("keydown");
  page.send("blur");
  page.send("keydown", { repeat: true });
  assert.equal(page.video.playCalls, 0);
  page.send("keydown");
  assert.equal(page.video.playCalls, 1);
});

test("a held Space still consumes keyup after focus moves to an input", () => {
  const page = createPage();
  page.send("keydown");
  const target = new Element("input");
  assert.equal(page.send("keydown", { repeat: true, target }).defaultPrevented, true);
  assert.equal(page.send("keyup", { target }).defaultPrevented, true);
  assert.equal(page.send("keydown", { target }).defaultPrevented, false);
});

test("playback rejection is reported", async () => {
  const page = createPage();
  const error = new Error("Playback not allowed");
  page.video.paused = true;
  page.video.play = () => Promise.reject(error);
  page.send("keydown");
  await Promise.resolve();
  assert.equal(page.errors.length, 1);
  assert.equal(page.errors[0][1], error);
});

test("pointer holds restore the chosen speed without cancelling pointer events", () => {
  for (const rate of [0.75, 1, 1.5, 2]) {
    const page = createPage();
    page.video.playbackRate = rate;
    page.flushRates();
    const down = page.send("pointerdown", { target: page.video });
    assert.equal(down.defaultPrevented, false);
    assert.equal(down.stopped, false);
    page.video.playbackRate = 2;
    page.flushRates();
    assert.equal(page.video.playbackRate, rate);
    page.send("pointerup");
    page.flushTimers();
    page.video.playbackRate = 1.25;
    page.flushRates();
    assert.equal(page.video.playbackRate, 1.25);
  }
});

test("release restores even when the ratechange event has not arrived", () => {
  const page = createPage();
  page.video.playbackRate = 1.5;
  page.send("pointerdown", { target: page.video });
  page.video.playbackRate = 2;
  page.send("pointerup");
  assert.equal(page.video.playbackRate, 1.5);
  // Simulate YouTube's release handler running after the capture listener.
  page.video.playbackRate = 1;
  page.flushRates();
  page.flushTimers();
  assert.equal(page.video.playbackRate, 1.5);
});

test("control clicks, right clicks, and secondary pointers allow deliberate speed changes", () => {
  for (const options of [
    { target: new Element("button") },
    { target: new Element("div", { class: "ytp-chrome-bottom" }) },
    { target: new Element("div", { class: "ytp-settings-menu" }) },
    { target: new Element("div") },
    { button: 2 },
    { isPrimary: false },
  ]) {
    const page = createPage();
    page.send("pointerdown", { target: page.video, ...options });
    page.video.playbackRate = 1.5;
    page.flushRates();
    assert.equal(page.video.playbackRate, 1.5);
  }
});

test("each player has its own hold snapshot and Space selects the targeted player", () => {
  const page = createPage();
  const second = page.addVideo();
  second.playbackRate = 1.5;
  page.send("pointerdown", { target: second, pointerId: 2 });
  page.video.playbackRate = 1.25;
  second.playbackRate = 2;
  page.flushRates();
  assert.equal(page.video.playbackRate, 1.25);
  assert.equal(second.playbackRate, 1.5);
  page.send("keydown", { target: second.parent });
  assert.equal(second.pauseCalls, 1);
  assert.equal(page.video.pauseCalls, 0);
});

test("a bare video target does not guard a different video", () => {
  const page = createPage();
  const second = page.addVideo();
  second.parent = null;
  page.send("pointerdown", { target: second });
  second.playbackRate = 2;
  page.video.playbackRate = 1.5;
  page.flushRates();
  assert.equal(second.playbackRate, 1);
  assert.equal(page.video.playbackRate, 1.5);
});

test("cancel, blur, and hidden documents release speed protection", () => {
  for (const end of ["pointercancel", "blur", "visibilitychange"]) {
    const page = createPage();
    page.send("pointerdown", { target: page.video });
    page.video.playbackRate = 2;
    page.document.hidden = true;
    page.send(end);
    page.flushTimers();
    assert.equal(page.video.playbackRate, 1);
    page.video.playbackRate = 1.5;
    page.flushRates();
    assert.equal(page.video.playbackRate, 1.5);
  }
});

test("an earlier release timer cannot clear a new hold using the same pointer", () => {
  const page = createPage();
  page.send("pointerdown", { target: page.video });
  page.send("pointerup");
  page.send("pointerdown", { target: page.video });
  page.flushTimers();
  page.video.playbackRate = 2;
  page.flushRates();
  assert.equal(page.video.playbackRate, 1);
});

function createPage() {
  const listeners = new Map();
  const timers = [];
  const rateEvents = [];
  const videos = [];
  const errors = [];
  const forwarded = [];
  const body = new Element("body");
  const document = {
    hidden: false,
    addEventListener,
    querySelector: () => videos[0] ?? null,
  };
  const window = { addEventListener };
  const page = {
    document, forwarded, errors, send, addVideo,
    flushTimers() {
      while (timers.length) timers.shift()();
    },
    flushRates() {
      let count = 0;
      while (rateEvents.length) {
        assert.ok(count++ < 100, "rate restoration must settle without an event loop");
        send("ratechange", { target: rateEvents.shift() });
      }
    },
  };
  page.video = addVideo();
  vm.runInNewContext(source, {
    window, document, Element,
    console: { error: (...args) => errors.push(args) },
    setTimeout: (callback) => timers.push(callback),
  });
  return page;

  function addEventListener(type, handler) {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(handler);
  }

  function send(type, options = {}) {
    const event = {
      type, code: "Space", target: body, button: 0, pointerId: 1,
      isPrimary: true, repeat: false, defaultPrevented: false, stopped: false,
      preventDefault() { this.defaultPrevented = true; },
      stopImmediatePropagation() { this.stopped = true; },
      ...options,
    };
    for (const handler of listeners.get(type) ?? []) {
      handler(event);
      if (event.stopped) break;
    }
    if (!event.stopped) forwarded.push(event);
    return event;
  }

  function addVideo() {
    const player = new Element("div", { class: "html5-video-player" }, body);
    const video = new Element("video", { class: "html5-main-video" }, player);
    let rate = 1;
    Object.defineProperty(video, "playbackRate", {
      get: () => rate,
      set(value) {
        rate = value;
        rateEvents.push(video);
      },
    });
    video.paused = false;
    video.playCalls = 0;
    video.pauseCalls = 0;
    video.play = () => {
      video.playCalls++;
      video.paused = false;
      return Promise.resolve();
    };
    video.pause = () => {
      video.pauseCalls++;
      video.paused = true;
    };
    videos.push(video);
    return video;
  }
}

class Element {
  constructor(tag, attributes = {}, parent = null) {
    this.tagName = tag.toUpperCase();
    this.attributes = attributes;
    this.parent = parent;
    this.children = [];
    if (parent) parent.children.push(this);
  }

  get isContentEditable() {
    if (this.attributes.contenteditable !== undefined) {
      return this.attributes.contenteditable === "true";
    }
    return this.parent?.isContentEditable ?? false;
  }

  closest(selectors) {
    for (let element = this; element; element = element.parent) {
      if (selectors.split(",").some((selector) => element.matches(selector))) return element;
    }
    return null;
  }

  matches(selector) {
    if (selector.startsWith(".")) return this.attributes.class === selector.slice(1);
    if (selector.startsWith("[role=")) return this.attributes.role === selector.slice(7, -2);
    if (selector === "a[href]") return this.tagName === "A" && "href" in this.attributes;
    return this.tagName === selector.toUpperCase();
  }

  querySelector(selector) {
    for (const child of this.children) {
      if (child.matches(selector)) return child;
      const match = child.querySelector(selector);
      if (match) return match;
    }
    return null;
  }
}
