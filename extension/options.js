const D = { apiUrl: "http://127.0.0.1:8000", apiKey: "", deepMode: false, autoBlock: true };
chrome.storage.sync.get(D, (s) => {
  document.getElementById("apiUrl").value = s.apiUrl;
  document.getElementById("apiKey").value = s.apiKey;
  document.getElementById("deepMode").checked = s.deepMode;
  document.getElementById("autoBlock").checked = s.autoBlock;
});
document.getElementById("save").onclick = () => {
  chrome.storage.sync.set({
    apiUrl: document.getElementById("apiUrl").value.trim() || D.apiUrl,
    apiKey: document.getElementById("apiKey").value,
    deepMode: document.getElementById("deepMode").checked,
    autoBlock: document.getElementById("autoBlock").checked,
  }, () => { document.getElementById("ok").textContent = "Saved ✓"; setTimeout(() => (document.getElementById("ok").textContent = ""), 1500); });
};
