/**
 * Child Safe Browsing — Background Service Worker
 *
 * Orchestrates communication between content scripts and the Python backend.
 * Runs persistently in the background (Manifest V3 service worker).
 */

const API_BASE = "http://127.0.0.1:8000/api";

let currentUser = "unknown";
let currentPolicy = "filtered"; // "unrestricted" | "filtered" | "locked"
let backendOnline = false;

// --- Backend Communication ---

async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      backendOnline = true;
      return data;
    }
  } catch (_) {
    // Backend unreachable
  }
  backendOnline = false;
  return null;
}

async function identifyUser() {
  try {
    const res = await fetch(`${API_BASE}/identify`, { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      currentUser = data.user;
      currentPolicy = data.user === "parent" ? "unrestricted" : "filtered";
      return data;
    }
  } catch (_) {
    // Identification failed
  }
  return { user: "unknown", confidence: 0, message: "Backend unreachable" };
}

async function classifyPage(text, imageUrls) {
  try {
    const res = await fetch(`${API_BASE}/classify/page`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, image_urls: imageUrls }),
    });
    if (res.ok) return await res.json();
  } catch (_) {
    // Classification failed
  }
  return { action: "allow", combined_score: 0 };
}

async function checkUrl(url) {
  try {
    const res = await fetch(`${API_BASE}/url-check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (res.ok) return await res.json();
  } catch (_) {
    // URL check failed
  }
  return { is_safe: true, action: "allow" };
}

// --- Message Handler (from popup and content scripts) ---

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "GET_STATUS") {
    checkBackendHealth().then((health) => {
      sendResponse({
        backendOnline: backendOnline,
        currentUser: currentUser,
        currentPolicy: currentPolicy,
        health: health,
      });
    });
    return true; // async response
  }

  if (message.type === "CLASSIFY_PAGE") {
    if (currentPolicy === "unrestricted") {
      sendResponse({ action: "allow", combined_score: 0 });
      return;
    }
    classifyPage(message.text, message.imageUrls).then(sendResponse);
    return true;
  }

  if (message.type === "CHECK_URL") {
    checkUrl(message.url).then(sendResponse);
    return true;
  }

  if (message.type === "IDENTIFY_USER") {
    identifyUser().then(sendResponse);
    return true;
  }
});

// --- Periodic Identity Check (every 30 seconds) ---

chrome.alarms.create("identityCheck", { periodInMinutes: 0.5 });

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === "identityCheck") {
    identifyUser();
  }
});

// --- Sync current user from backend (on startup and after enrollment) ---

async function syncCurrentUser() {
  try {
    const res = await fetch(`${API_BASE}/current-user`);
    if (res.ok) {
      const data = await res.json();
      currentUser = data.user;
      currentPolicy = data.policy || (data.user === "parent" ? "unrestricted" : "filtered");
    }
  } catch (_) {
    // Backend unreachable
  }
}

// --- Initial health check on startup ---

checkBackendHealth().then((health) => {
  if (health) {
    console.log("[ChildSafe] Backend connected:", health);
    syncCurrentUser();
  } else {
    console.warn("[ChildSafe] Backend offline. Start the Python server.");
  }
});
