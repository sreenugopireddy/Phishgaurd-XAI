const q = new URLSearchParams(location.search);
const url = q.get("url") || "";
const p = parseFloat(q.get("p") || "0");
let reasons = [];
try { reasons = JSON.parse(q.get("reasons") || "[]"); } catch (e) {}

document.getElementById("url").textContent = url;           // textContent: never inject the URL as HTML
document.getElementById("prob").textContent = (p * 100).toFixed(1) + "%";
requestAnimationFrame(() => { document.getElementById("bar").style.width = Math.round(p * 100) + "%"; });
const ul = document.getElementById("reasons");
(reasons.length ? reasons : ["The machine-learning model scored this page as highly likely to be phishing."]).forEach((r) => {
  const li = document.createElement("li"); li.textContent = r; ul.appendChild(li);
});

document.getElementById("back").onclick = () => {
  chrome.tabs.getCurrent((t) => chrome.tabs.update(t.id, { url: "chrome://newtab" }));
};
document.getElementById("proceed").onclick = () => {
  chrome.runtime.sendMessage({ type: "proceed", url }, () => { location.href = url; });
};
