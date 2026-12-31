(() => {
  "use strict";
  if (window.__subtitleOverlayInitialized) return;
  window.__subtitleOverlayInitialized = true;

  let subtitles = [];
  let timeOffset = 0;
  let activeVideo = null;
  let activeContainer = null;
  let overlay = null;
  let scanQueued = false;

  const isYouTube = /(^|\.)youtube\.com$/.test(location.hostname) || location.hostname === "youtu.be";

  function findVideo() {
    const videos = Array.from(document.querySelectorAll("video"))
      .filter((video) => video.isConnected && video.getBoundingClientRect().width > 0 && video.getBoundingClientRect().height > 0);
    // YouTube can keep preview or offscreen videos in the DOM; prefer its active player video.
    if (isYouTube) {
      const player = document.querySelector(".html5-video-player");
      const playerVideo = player?.querySelector("video");
      if (playerVideo && videos.includes(playerVideo)) return playerVideo;
    }
    return videos.find((video) => !video.paused && !video.ended) || videos[0] || null;
  }

  function getVideoContainer(video) {
    return isYouTube
      ? (video.closest(".html5-video-player") || video.parentElement || document.body)
      : (video.parentElement || document.body);
  }

  function removeOverlay() {
    overlay?.remove();
    overlay = null;
    activeContainer?.classList.remove("subtitle-overlay-host");
    activeContainer = null;
  }

  function moveOverlay(event) {
    if (!overlay || !activeContainer) return;
    const bounds = activeContainer.getBoundingClientRect();
    const box = overlay.getBoundingClientRect();
    const left = Math.max(0, Math.min(bounds.width - box.width, event.clientX - bounds.left - box.width / 2));
    const top = Math.max(0, Math.min(bounds.height - box.height, event.clientY - bounds.top - 12));
    overlay.style.left = `${left + box.width / 2}px`;
    overlay.style.top = `${top}px`;
    overlay.style.bottom = "auto";
    overlay.style.transform = "translateX(-50%)";
  }

  function makeOverlay(video, container) {
    removeOverlay();
    activeContainer = container;
    container.classList.add("subtitle-overlay-host");
    overlay = document.createElement("div");
    overlay.id = "custom-subtitle-overlay";
    overlay.setAttribute("role", "region");
    overlay.setAttribute("aria-label", "Synchronized subtitles; drag subtitle text to reposition");

    const text = document.createElement("div");
    text.className = "subtitle-overlay-text";
    text.textContent = "Subtitles loaded";
    text.title = "Drag to reposition subtitles";
    text.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      text.setPointerCapture(event.pointerId);
      overlay.classList.add("subtitle-dragging");
      moveOverlay(event);
    });
    text.addEventListener("pointermove", (event) => {
      if (text.hasPointerCapture(event.pointerId)) {
        event.preventDefault();
        event.stopPropagation();
        moveOverlay(event);
      }
    });
    const stopDragging = (event) => {
      if (text.hasPointerCapture(event.pointerId)) text.releasePointerCapture(event.pointerId);
      overlay?.classList.remove("subtitle-dragging");
    };
    text.addEventListener("pointerup", stopDragging);
    text.addEventListener("pointercancel", stopDragging);

    const controls = document.createElement("div");
    controls.className = "subtitle-overlay-controls";
    for (const [label, delta, title] of [["−0.5s", -0.5, "Show subtitles earlier"], ["+0.5s", 0.5, "Show subtitles later"]]) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.title = title;
      button.setAttribute("aria-label", `${title}; current offset ${label}`);
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        timeOffset += delta;
        updateSubtitle();
      });
      controls.append(button);
    }
    overlay.append(text, controls);
    container.append(overlay);
  }

  function updateSubtitle() {
    if (!activeVideo || !overlay) return;
    const currentTime = activeVideo.currentTime + timeOffset;
    // Binary search finds the last cue that may contain the current playback time.
    let low = 0;
    let high = subtitles.length - 1;
    let candidate = -1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      if (subtitles[middle].startInSeconds <= currentTime) {
        candidate = middle;
        low = middle + 1;
      } else high = middle - 1;
    }
    const cue = candidate >= 0 && currentTime <= subtitles[candidate].endInSeconds ? subtitles[candidate] : null;
    const text = overlay.querySelector(".subtitle-overlay-text");
    const nextText = cue ? cue.text : "";
    if (text.textContent !== nextText) text.textContent = nextText;
    overlay.classList.toggle("subtitle-visible", Boolean(cue));
  }

  function attach(video) {
    const container = video ? getVideoContainer(video) : null;
    if (video === activeVideo && container === activeContainer) return;
    activeVideo?.removeEventListener("timeupdate", updateSubtitle);
    activeVideo?.removeEventListener("seeked", updateSubtitle);
    activeVideo?.removeEventListener("loadedmetadata", updateSubtitle);
    activeVideo = video;
    if (!video || !container) {
      removeOverlay();
      return;
    }
    makeOverlay(video, container);
    video.addEventListener("timeupdate", updateSubtitle);
    video.addEventListener("seeked", updateSubtitle);
    // YouTube commonly reuses its <video> element when navigating between videos.
    video.addEventListener("loadedmetadata", updateSubtitle);
    updateSubtitle();
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (message?.type !== "LOAD_SUBTITLES" || !Array.isArray(message.subtitles)) return;
    subtitles = message.subtitles
      .filter((cue) => Number.isFinite(cue.startInSeconds) && Number.isFinite(cue.endInSeconds) && typeof cue.text === "string")
      .sort((a, b) => a.startInSeconds - b.startInSeconds);
    timeOffset = 0;
    scanForVideo();
    sendResponse({ ok: true, pending: !activeVideo });
  });

  function scanForVideo() {
    scanQueued = false;
    const video = findVideo();
    const container = video ? getVideoContainer(video) : null;
    if (video !== activeVideo || container !== activeContainer || (activeVideo && !activeVideo.isConnected)) {
      attach(video);
    } else if (video) {
      // The element may be reused across YouTube SPA route changes; refresh at its new time.
      updateSubtitle();
    }
  }

  function queueScan() {
    if (scanQueued) return;
    scanQueued = true;
    requestAnimationFrame(scanForVideo);
  }

  const observer = new MutationObserver(queueScan);
  observer.observe(document.documentElement, { childList: true, subtree: true });
  // YouTube's player and media source can change without replacing the video node.
  window.addEventListener("yt-navigate-finish", queueScan);
  window.addEventListener("yt-page-data-updated", queueScan);
  window.addEventListener("popstate", queueScan);
  document.addEventListener("loadedmetadata", queueScan, true);
  window.setInterval(scanForVideo, 1000);
  scanForVideo();
})();
