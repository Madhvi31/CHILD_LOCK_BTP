/**
 * Child Safe Browsing — Popup Script
 * Handles status display and parent face enrollment flow.
 */

const API_BASE = "http://127.0.0.1:8000/api";

document.addEventListener("DOMContentLoaded", () => {
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const userName = document.getElementById("userName");
  const userIcon = document.getElementById("userIcon");
  const policyBadge = document.getElementById("policyBadge");
  const policyText = document.getElementById("policyText");
  const modFaceDot = document.getElementById("mod-face");

  const enrollmentNeeded = document.getElementById("enrollmentNeeded");
  const enrollmentProgress = document.getElementById("enrollmentProgress");
  const enrollmentDone = document.getElementById("enrollmentDone");
  const startEnrollBtn = document.getElementById("startEnrollBtn");
  const resetEnrollBtn = document.getElementById("resetEnrollBtn");
  const enrollProgressText = document.getElementById("enrollProgressText");
  const progressFill = document.getElementById("progressFill");

  // --- Fetch and display status ---

  chrome.runtime.sendMessage({ type: "GET_STATUS" }, (response) => {
    if (!response) {
      statusText.textContent = "Extension Error";
      return;
    }

    if (response.backendOnline) {
      statusDot.classList.remove("offline");
      statusDot.classList.add("online");
      statusText.textContent = "Connected";
      checkEnrollmentStatus();
    } else {
      statusDot.classList.remove("online");
      statusDot.classList.add("offline");
      statusText.textContent = "Offline — Start the backend";
    }

    const user = response.currentUser || "unknown";
    userName.textContent = user.charAt(0).toUpperCase() + user.slice(1);

    if (user === "parent") {
      userIcon.textContent = "👨";
    } else if (user === "child") {
      userIcon.textContent = "🧒";
    } else {
      userIcon.textContent = "👤";
    }

    const policy = response.currentPolicy || "filtered";
    policyText.textContent = policy + " mode";
    policyBadge.className = "policy-badge " + policy;

    if (response.health && response.health.modules) {
      const modules = response.health.modules;
      if (modules.face_recognition === "active") {
        document.getElementById("mod-face").classList.replace("placeholder", "online");
      }
      if (modules.text_classification === "active") {
        document.getElementById("mod-text").classList.replace("placeholder", "online");
      }
      if (modules.image_classification === "active") {
        document.getElementById("mod-image").classList.replace("placeholder", "online");
      }
      if (modules.url_detection === "active") {
        document.getElementById("mod-url").classList.replace("placeholder", "online");
      }
    }
  });

  // --- Enrollment Status ---

  async function checkEnrollmentStatus() {
    try {
      const res = await fetch(`${API_BASE}/enrollment-status`);
      if (!res.ok) return;
      const data = await res.json();

      if (data.is_enrolled) {
        enrollmentNeeded.style.display = "none";
        enrollmentProgress.style.display = "none";
        enrollmentDone.style.display = "block";
      } else {
        enrollmentNeeded.style.display = "block";
        enrollmentProgress.style.display = "none";
        enrollmentDone.style.display = "none";
      }
    } catch (_) {
      // Backend not reachable
    }
  }

  // --- Enrollment Flow (5 webcam captures) ---

  const ENROLL_COUNT = 5;

  startEnrollBtn.addEventListener("click", async () => {
    enrollmentNeeded.style.display = "none";
    enrollmentProgress.style.display = "block";

    let successCount = 0;

    for (let i = 0; i < ENROLL_COUNT; i++) {
      enrollProgressText.textContent = `Capturing face ${i + 1} of ${ENROLL_COUNT}... Look at the camera.`;
      progressFill.style.width = `${((i) / ENROLL_COUNT) * 100}%`;

      try {
        const res = await fetch(`${API_BASE}/enroll-webcam`, { method: "POST" });
        const data = await res.json();

        if (data.success) {
          successCount++;
        } else {
          enrollProgressText.textContent = `Capture ${i + 1} failed: ${data.message}. Retrying...`;
        }
      } catch (_) {
        enrollProgressText.textContent = `Capture ${i + 1} failed: backend error. Retrying...`;
      }

      // Brief pause between captures for slight pose variation
      if (i < ENROLL_COUNT - 1) {
        await new Promise((r) => setTimeout(r, 1500));
      }
    }

    progressFill.style.width = "100%";

    if (successCount >= 3) {
      enrollProgressText.textContent = `Enrollment complete! ${successCount}/${ENROLL_COUNT} faces captured.`;
      setTimeout(() => {
        enrollmentProgress.style.display = "none";
        enrollmentDone.style.display = "block";
        // Trigger an immediate identity check
        chrome.runtime.sendMessage({ type: "IDENTIFY_USER" });
      }, 1500);
    } else {
      enrollProgressText.textContent = `Only ${successCount}/${ENROLL_COUNT} succeeded. Please try again with better lighting.`;
      setTimeout(() => {
        enrollmentProgress.style.display = "none";
        enrollmentNeeded.style.display = "block";
      }, 3000);
    }
  });

  // --- Reset Enrollment ---

  resetEnrollBtn.addEventListener("click", async () => {
    try {
      await fetch(`${API_BASE}/enrollments`, { method: "DELETE" });
      enrollmentDone.style.display = "none";
      enrollmentNeeded.style.display = "block";
      userName.textContent = "Unknown";
      userIcon.textContent = "👤";
      policyText.textContent = "filtered mode";
      policyBadge.className = "policy-badge filtered";
    } catch (_) {
      // Ignore
    }
  });
});
