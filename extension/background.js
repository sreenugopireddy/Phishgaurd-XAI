// PhishGuard-XAI service worker (Manifest V3).
// Flow: navigation starts -> URL fast-path scan -> BLOCK redirects to an interstitial, WARN sets an amber badge.
// After the page loads, "deep mode" (optional) sends the page HTML for the full path and can escalate.

const DEFAULTS = { apiUrl: "http://127.0.0.1:8000", apiKey: "", deepMode: false, autoBlock: true };
const CACHE_TTL_MS = 10 * 60 * 1000;
const cache = new Map();      // url -> {ts, res}
const allow = new Map();      // origin -> expiry (user clicked "proceed anyway")

async function settings() {
  return Object.assign({}, DEFAULTS, await chrome.storage.sync.get(DEFAULTS));
}

function skip(url) {
  try {
    const u = new URL(url);
    if (!/^https?:$/.test(u.protocol)) return true;
    if (["localhost", "127.0.0.1", "[::1]"].includes(u.hostname)) return true;
    return false;
  } catch { return true; }
}

async function callApi(payload) {
  const s = await settings();
  const headers = { "Content-Type": "application/json" };
  if (s.apiKey) headers["X-API-Key"] = s.apiKey;
  const r = await fetch(s.apiUrl.replace(/\/$/, "") + "/scan", {
    method: "POST", headers, body: JSON.stringify(Object.assign({ source: "extension" }, payload)),
  });
  if (!r.ok) throw new Error("API " + r.status);
  return r.json();
}

function badge(tabId, state) {
  const map = { SAFE: ["✓", "#10b981"], WARN: ["!", "#f59e0b"], BLOCK: ["✕", "#ef4444"], ERR: ["?", "#6b7280"] };
  const [text, color] = map[state] || map.ERR;
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setBadgeBackgroundColor({ tabId, color });
}

function interstitial(tabId, url, res) {
  const reasons = res.rules.filter(r => r.severity !== "info").slice(0, 4).map(r => r.title);
  const q = new URLSearchParams({
    url, p: String(res.probability), reasons: JSON.stringify(reasons),
    state: res.verdict.state,
  });
  chrome.tabs.update(tabId, { url: chrome.runtime.getURL("warning.html") + "?" + q.toString() });
}

async function handle(tabId, url, html) {
  if (skip(url)) return;
  const origin = new URL(url).origin;
  if ((allow.get(origin) || 0) > Date.now()) { badge(tabId, "WARN"); return; }
  const s = await settings();
  try {
    let res;
    const hit = cache.get(url + (html ? "#full" : ""));
    if (hit && Date.now() - hit.ts < CACHE_TTL_MS) res = hit.res;
    else {
      res = await callApi(html ? { url, html } : { url });
      cache.set(url + (html ? "#full" : ""), { ts: Date.now(), res });
    }
    await chrome.storage.session.set({ ["tab" + tabId]: { url, res } });
    badge(tabId, res.verdict.state);
    if (res.verdict.state === "BLOCK" && s.autoBlock) interstitial(tabId, url, res);
  } catch (e) {
    badge(tabId, "ERR");
  }
}

chrome.webNavigation.onBeforeNavigate.addListener((d) => {
  if (d.frameId === 0) handle(d.tabId, d.url, null);
});

chrome.webNavigation.onCompleted.addListener(async (d) => {
  if (d.frameId !== 0 || skip(d.url)) return;
  const s = await settings();
  if (!s.deepMode) return;
  try {
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: d.tabId },
      func: () => document.documentElement.outerHTML.slice(0, 600000),
    });
    if (result && result.length > 100) handle(d.tabId, d.url, result);
  } catch { /* restricted page */ }
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === "proceed") {                       // user accepted the risk for this origin (1 hour)
    try { allow.set(new URL(msg.url).origin, Date.now() + 3600 * 1000); } catch {}
    sendResponse({ ok: true });
  } else if (msg.type === "deepscan") {               // popup button: send current page HTML
    (async () => {
      try {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId: msg.tabId },
          func: () => document.documentElement.outerHTML.slice(0, 600000),
        });
        const res = await callApi({ url: msg.url, html: result });
        await chrome.storage.session.set({ ["tab" + msg.tabId]: { url: msg.url, res } });
        badge(msg.tabId, res.verdict.state);
        sendResponse({ ok: true, res });
      } catch (e) { sendResponse({ ok: false, error: String(e) }); }
    })();
    return true;
  }
});

chrome.tabs.onRemoved.addListener((tabId) => chrome.storage.session.remove("tab" + tabId));
