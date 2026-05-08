/**
 * Child Safe Browsing — Content Script
 *
 * Runs on every webpage. It checks the URL, extracts page text and images,
 * sends them for classification, and applies blur/block actions.
 */

(function () {
  "use strict";

  const BLOCKED_PAGE_HTML = `
    <div id="childsafe-blocked" style="
      position: fixed; top: 0; left: 0; width: 100%; height: 100%;
      background: #1a1a2e; color: white; z-index: 2147483647;
      display: flex; flex-direction: column; align-items: center;
      justify-content: center; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    ">
      <div style="font-size: 64px; margin-bottom: 20px;">Shield</div>
      <h1 style="font-size: 28px; margin-bottom: 10px;">Page Blocked</h1>
      <p id="childsafe-block-reason" style="font-size: 16px; color: #a0a0b0; max-width: 480px; text-align: center;">
        This page has been blocked because it may contain content that is not safe for young users.
      </p>
    </div>
  `;

  function extractPageText() {
    const body = document.body;
    if (!body) return "";
    return body.innerText.substring(0, 5000);
  }

  function extractImageUrls() {
    const images = document.querySelectorAll("img[src]");
    const urls = [];
    images.forEach((img) => {
      if (img.src && img.src.startsWith("http") && img.naturalWidth > 100) {
        urls.push(img.src);
      }
    });
    return [...new Set(urls)].slice(0, 10);
  }

  function blurImages(flaggedUrls) {
    if (!flaggedUrls || flaggedUrls.length === 0) return;
    const images = document.querySelectorAll("img[src]");
    images.forEach((img) => {
      if (flaggedUrls.includes(img.src)) {
        img.classList.add("childsafe-blurred");
      }
    });
  }

  function blockPage(reason) {
    document.body.innerHTML = BLOCKED_PAGE_HTML;
    const reasonEl = document.getElementById("childsafe-block-reason");
    if (reason && reasonEl) {
      reasonEl.textContent = reason;
    }
  }

  function sendRuntimeMessage(payload) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage(payload, (response) => resolve(response));
    });
  }

  async function analyzePage() {
    const urlResult = await sendRuntimeMessage({
      type: "CHECK_URL",
      url: window.location.href,
    });

    if (urlResult && urlResult.action === "block") {
      blockPage(urlResult.message || "This URL was blocked as suspicious.");
      return;
    }

    const pageText = extractPageText();
    const imageUrls = extractImageUrls();
    if (!pageText && imageUrls.length === 0) return;

    const response = await sendRuntimeMessage({
      type: "CLASSIFY_PAGE",
      text: pageText,
      imageUrls: imageUrls,
    });

    if (!response) return;

    if (response.action === "block") {
      blockPage(response.message);
    } else if (response.action === "blur") {
      blurImages(response.flagged_images || []);
    }
  }

  // Wait for page to fully load, then analyze.
  if (document.readyState === "complete") {
    analyzePage();
  } else {
    window.addEventListener("load", analyzePage);
  }
})();
