"use strict";

const fileInput = document.getElementById("subtitle-file");
const loadButton = document.getElementById("load-button");
const status = document.getElementById("status");

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("error", isError);
}

function parseTimestamp(value) {
  const match = value.trim().match(/^(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})$/);
  if (!match) throw new Error(`Invalid timestamp: ${value}`);
  const [, hours, minutes, seconds, fraction] = match;
  const millis = Number(fraction.padEnd(3, "0"));
  return Number(hours) * 3600 + Number(minutes) * 60 + Number(seconds) + millis / 1000;
}

function parseSrt(source) {
  const normalized = source.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("The selected file is empty.");
  const blocks = normalized.split(/\n\s*\n/);
  return blocks.map((block, index) => {
    const lines = block.split("\n");
    const id = Number(lines[0].trim());
    if (!Number.isInteger(id) || id < 0) throw new Error(`Invalid cue number in block ${index + 1}.`);
    const timing = lines[1]?.match(/^\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s+-->\s+(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$/);
    if (!timing) throw new Error(`Invalid timing line in subtitle block ${index + 1}.`);
    const startInSeconds = parseTimestamp(timing[1]);
    const endInSeconds = parseTimestamp(timing[2]);
    const text = lines.slice(2).join("\n").trim();
    if (!text || endInSeconds < startInSeconds) throw new Error(`Invalid or empty subtitle cue ${id}.`);
    return { id, startInSeconds, endInSeconds, text };
  });
}

loadButton.addEventListener("click", async () => {
  const file = fileInput.files?.[0];
  if (!file) return setStatus("Choose an .srt file first.", true);
  loadButton.disabled = true;
  setStatus("Reading subtitles…");
  try {
    const subtitles = parseSrt(await file.text());
    const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
    if (!tab?.id || !/^https?:/.test(tab.url || "")) {
      throw new Error("Open an HTTP or HTTPS page with an HTML5 video first.");
    }
    try {
      const result = await chrome.tabs.sendMessage(tab.id, { type: "LOAD_SUBTITLES", subtitles });
      if (!result?.ok) throw new Error(result?.error || "Could not attach subtitles to this page.");
    } catch (firstError) {
      // Covers pages opened before the extension was installed or content scripts were enabled.
      if (firstError.message?.includes("No visible HTML5 video")) throw firstError;
      await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["styles.css"] });
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
      const result = await chrome.tabs.sendMessage(tab.id, { type: "LOAD_SUBTITLES", subtitles });
      if (!result?.ok) throw new Error(result?.error || "Could not attach subtitles to this page.");
    }
    setStatus(`Loaded ${subtitles.length} subtitle cues.`);
  } catch (error) {
    setStatus(error.message || "Could not load subtitles on this page.", true);
  } finally {
    loadButton.disabled = false;
  }
});
