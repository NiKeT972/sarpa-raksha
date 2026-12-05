// Sarpa Raksha service worker: keeps the app shell (HTML, JS, CSS, icons, onnxruntime wasm) available offline.
// The ONNX models are cached separately by src/onnxInfer.js (Cache Storage "sarpa-models-*").
//  - page loads: network first (so a new deploy shows up), cached copy when offline
//  - other same-origin GETs (static/*, ort/*, icons): cache first, then network (and cache the response)
const SHELL = "sarpa-shell-v1";
const PRECACHE = ["/", "/index.html", "/manifest.json", "/favicon.ico", "/logo192.png", "/logo512.png",
  "/ort/ort-wasm-simd-threaded.mjs", "/ort/ort-wasm-simd-threaded.wasm"];

self.addEventListener("install", event => {
  event.waitUntil(caches.open(SHELL).then(c => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", event => {
  event.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k.startsWith("sarpa-shell-") && k !== SHELL).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", event => {
  const req = event.request;
  const url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== self.location.origin) return;   // models on HF, APIs: not ours
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/models/")) return;

  if (req.mode === "navigate") {
    event.respondWith(fetch(req)
      .then(res => { const copy = res.clone(); caches.open(SHELL).then(c => c.put("/index.html", copy)); return res; })
      .catch(() => caches.match("/index.html")));
    return;
  }
  event.respondWith(caches.match(req).then(hit => hit || fetch(req).then(res => {
    if (res.ok) { const copy = res.clone(); caches.open(SHELL).then(c => c.put(req, copy)); }
    return res;
  })));
});
