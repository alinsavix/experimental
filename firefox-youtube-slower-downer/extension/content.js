(() => {
  "use strict";

  const controls = [
    "input", "textarea", "select", "button", "a[href]", "summary",
    "[role='textbox']", "[role='button']", "[role='link']",
    "[role='slider']", "[role='menuitem']", "[role='combobox']",
    ".ytp-chrome-bottom", ".ytp-chrome-top", ".ytp-settings-menu",
    ".ytp-ce-element", ".ytp-popup", ".ytp-endscreen-content",
  ].join(",");
  const pointerHolds = new Map();
  let spaceVideo = null;

  window.addEventListener("keydown", onKeyDown, true);
  window.addEventListener("keyup", onKeyUp, true);
  window.addEventListener("pointerdown", onPointerDown, true);
  window.addEventListener("pointerup", onPointerEnd, true);
  window.addEventListener("pointercancel", onPointerEnd, true);
  window.addEventListener("ratechange", onRateChange, true);
  window.addEventListener("blur", resetHolds);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) resetHolds();
  });

  function onKeyDown(event) {
    if (event.code !== "Space") return;
    if (spaceVideo) {
      blockKey(event);
      return;
    }
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (isControl(event.target)) return;

    const video = findVideo(event.target);
    if (!video) return;

    // Hide the initial event too: YouTube can start its timer before key repeats.
    blockKey(event);
    if (event.repeat) return;
    spaceVideo = video;
    if (video.paused) {
      video.play().catch((error) => {
        console.error("YouTube Slower Downer could not resume playback:", error);
      });
    } else {
      video.pause();
    }
  }

  function onKeyUp(event) {
    if (event.code !== "Space" || !spaceVideo) return;
    blockKey(event);
    spaceVideo = null;
  }

  function blockKey(event) {
    event.preventDefault();
    event.stopImmediatePropagation();
  }

  function isControl(target) {
    return target instanceof Element &&
      (target.isContentEditable || target.closest(controls) !== null);
  }

  function findVideo(target) {
    if (target instanceof Element && target.tagName === "VIDEO") return target;
    const player = target instanceof Element
      ? target.closest(".html5-video-player")
      : null;
    return player
      ? player.querySelector("video")
      : document.querySelector("video.html5-main-video") ??
          document.querySelector("video");
  }

  function onPointerDown(event) {
    if (event.button !== 0 || event.isPrimary === false) return;
    const target = event.target;
    if (!(target instanceof Element) || isControl(target)) return;
    if (target.tagName !== "VIDEO" && !target.closest(".html5-video-player")) return;
    const video = findVideo(target);
    if (!video) return;

    const existing = findHold(video);
    pointerHolds.set(event.pointerId, {
      video,
      rate: existing ? existing.rate : video.playbackRate,
    });
  }

  function onPointerEnd(event) {
    const hold = pointerHolds.get(event.pointerId);
    if (!hold) return;
    restoreRate(hold);
    // Rate-change events and YouTube's release handler may run after pointerup.
    setTimeout(() => {
      if (pointerHolds.get(event.pointerId) === hold) {
        restoreRate(hold);
        pointerHolds.delete(event.pointerId);
      }
    }, 0);
  }

  function onRateChange(event) {
    const hold = findHold(event.target);
    if (hold) restoreRate(hold);
  }

  function findHold(video) {
    for (const hold of pointerHolds.values()) {
      if (hold.video === video) return hold;
    }
    return null;
  }

  function restoreRate(hold) {
    if (hold.video.playbackRate !== hold.rate) {
      hold.video.playbackRate = hold.rate;
    }
  }

  function resetHolds() {
    spaceVideo = null;
    for (const hold of pointerHolds.values()) restoreRate(hold);
    pointerHolds.clear();
  }
})();
