const $ = (id) => document.getElementById(id);
const show = (id, on) => $(id).classList.toggle("hidden", !on);

function render(res, url) {
  show("empty", false); show("error", false); show("result", true);
  const st = res.verdict.state;
  $("banner").className = "banner " + st;
  $("state").textContent = st === "SAFE" ? "LOOKS SAFE" : st === "WARN" ? "SUSPICIOUS" : "BLOCKED";
  $("prob").textContent = (res.probability * 100).toFixed(1) + "%";
  $("url").textContent = url;
  $("bar").style.width = Math.round(res.probability * 100) + "%";
  const why = $("why"); why.textContent = "";
  const items = res.rules.filter(r => r.severity !== "info").sort((a, b) => ["low","medium","high","critical"].indexOf(b.severity) - ["low","medium","high","critical"].indexOf(a.severity)).slice(0, 4).map(r => r.title);
  if (!items.length) res.top_features.slice(0, 3).forEach(f => items.push(f.meaning || f.feature));
  (items.length ? items : ["No suspicious signals found."]).forEach(t => { const li = document.createElement("li"); li.textContent = t; why.appendChild(li); });
  $("meta").textContent = `${res.path === "full" ? "Full scan (URL + page)" : "Fast scan (URL only)"} · ${res.latency_ms.total} ms`;
}

async function current() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function load() {
  const tab = await current();
  const data = (await chrome.storage.session.get("tab" + tab.id))["tab" + tab.id];
  if (data) render(data.res, data.url); else show("empty", true);
}

async function scan(deep) {
  const tab = await current();
  show("error", false);
  if (deep) {
    chrome.runtime.sendMessage({ type: "deepscan", tabId: tab.id, url: tab.url }, (r) => {
      if (r && r.ok) render(r.res, tab.url); else { $("error").textContent = "Deep scan failed: " + (r && r.error); show("error", true); }
    });
    return;
  }
  const s = await chrome.storage.sync.get({ apiUrl: "http://127.0.0.1:8000", apiKey: "" });
  try {
    const headers = { "Content-Type": "application/json" };
    if (s.apiKey) headers["X-API-Key"] = s.apiKey;
    const r = await fetch(s.apiUrl.replace(/\/$/, "") + "/scan", { method: "POST", headers, body: JSON.stringify({ url: tab.url, source: "extension" }) });
    if (!r.ok) throw new Error("API returned " + r.status);
    const res = await r.json();
    await chrome.storage.session.set({ ["tab" + tab.id]: { url: tab.url, res } });
    render(res, tab.url);
  } catch (e) {
    $("error").textContent = "Cannot reach the PhishGuard API (" + s.apiUrl + "). Is it running? " + e.message; show("error", true);
  }
}

$("scan").onclick = () => scan(false);
$("deep").onclick = () => scan(true);
load();
