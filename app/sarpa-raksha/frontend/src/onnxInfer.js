// On-device (in-browser) inference with onnxruntime-web: no Python server needed.
//
// Models are downloaded once from Hugging Face (MODEL_BASE), kept in the browser's Cache Storage, and
// read from there on every later visit, so the app also works offline after the first download.
// If MODEL_BASE cannot be reached, the app falls back to /models/ on its own host (local dev).
//
//   species.onnx  YOLO11n-cls (15 classes). Resize short side 224, centre-crop 224, /255, no mean/std
//                 (Ultralytics classify preprocessing). Output: softmax probabilities [1, 15].
//   venom.onnx    EfficientNetV2-S + linear head. Resize short side 232, centre-crop 224, /255, then
//                 ImageNet mean/std (torchvision preprocessing). Output: softmax [nonvenomous, venomous].
import * as ort from "onnxruntime-web";

export const MODEL_BASE = (process.env.REACT_APP_MODEL_BASE ||
  "https://huggingface.co/niketKorgaonkar/sarpa-raksha-models/resolve/main").replace(/\/$/, "");
const LOCAL_BASE = "/models";
const CACHE_NAME = "sarpa-models-v2";          // bump when the model files change
const FILES = {
  classes: "species_classes.json",
  species: "species.onnx",
  venom: "venom.onnx",
};
// Approximate sizes, used for the progress bar when the server sends no Content-Length.
const APPROX_BYTES = { species: 6.2e6, venom: 80.6e6 };

ort.env.wasm.wasmPaths = "/ort/";     // wasm runtime ships with the app (public/ort)
ort.env.wasm.numThreads = 1;          // single-thread: no cross-origin-isolation requirement

const VEN = { venom: "Venomous", antivenom: "Polyvalent ASV" };
const NON = { venom: "NonVenomous", toxicity: "None / mild local", antivenom: "Usually not required" };
const SPECIES_INFO = {
  Indian_Cobra:     { ...VEN, toxicity: "Neurotoxic + cytotoxic" },
  Common_Krait:     { ...VEN, toxicity: "Neurotoxic" },
  Russells_Viper:   { ...VEN, toxicity: "Haemotoxic + nephrotoxic" },
  Saw_Scaled_Viper: { ...VEN, toxicity: "Haemotoxic" },
  Pit_Viper:        { ...VEN, toxicity: "Local haemotoxic", antivenom: "Supportive; ASV if systemic" },
};
const pretty = s => s.replace(/_/g, " ");

// ---------------- download progress (shared with the UI) ----------------
// status: "idle" | "loading" | "ready" | "error"; loaded/total in bytes across both models.
let progress = { status: "idle", loaded: 0, total: APPROX_BYTES.species + APPROX_BYTES.venom, source: "" };
const listeners = new Set();
const emit = patch => { progress = { ...progress, ...patch }; listeners.forEach(fn => fn(progress)); };
export function subscribeModelProgress(fn) { listeners.add(fn); fn(progress); return () => listeners.delete(fn); }

async function openCache() {
  try { return typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null; } catch { return null; }
}

// Fetch one file as bytes, reporting progress; served from Cache Storage when already downloaded.
async function fetchBytes(base, file, onBytes) {
  const url = `${base}/${file}`;
  const cache = await openCache();
  const hit = cache && await cache.match(url);
  if (hit) { const buf = await hit.arrayBuffer(); onBytes(buf.byteLength, buf.byteLength); return buf; }

  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  let buf;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader(), chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length; onBytes(got, total);
    }
    const out = new Uint8Array(got); let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    buf = out.buffer;
  } else {
    buf = await res.arrayBuffer(); onBytes(buf.byteLength, buf.byteLength);
  }
  // HTML here means an SPA fallback page, not a model: never cache or use it.
  if ((res.headers.get("content-type") || "").includes("text/html")) throw new Error(`${url}: not a model file`);
  if (cache) try { await cache.put(url, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } })); } catch { /* quota: still usable this session */ }
  return buf;
}

async function loadFrom(base) {
  const seen = { species: [0, APPROX_BYTES.species], venom: [0, APPROX_BYTES.venom] };
  const report = key => (got, total) => {
    seen[key] = [got, total || Math.max(got, APPROX_BYTES[key])];
    emit({ loaded: seen.species[0] + seen.venom[0], total: seen.species[1] + seen.venom[1] });
  };
  const classesBuf = await fetchBytes(base, FILES.classes, () => {});
  const cls = JSON.parse(new TextDecoder().decode(classesBuf));
  const [sBuf, vBuf] = await Promise.all([
    fetchBytes(base, FILES.species, report("species")),
    fetchBytes(base, FILES.venom, report("venom")),
  ]);
  const opts = { executionProviders: ["wasm"] };
  const [s, v] = [await ort.InferenceSession.create(new Uint8Array(sBuf), opts),
                  await ort.InferenceSession.create(new Uint8Array(vBuf), opts)];
  return { cls, s, v };
}

let clsSession, venSession, classes, loading;
// Start (or join) the model download. Safe to call many times; the UI calls it early to warm up.
export function preloadModels() {
  if (clsSession) return Promise.resolve();
  if (!loading) loading = (async () => {
    emit({ status: "loading", loaded: 0, source: "hf" });
    let m;
    try { m = await loadFrom(MODEL_BASE); }
    catch (e) {
      console.warn("Model download from MODEL_BASE failed, trying /models/:", e.message);
      emit({ loaded: 0, source: "local" });
      m = await loadFrom(LOCAL_BASE);
    }
    classes = m.cls; clsSession = m.s; venSession = m.v;
    emit({ status: "ready", loaded: progress.total });
  })().catch(e => { loading = null; emit({ status: "error" }); throw e; });
  return loading;
}
const ensure = preloadModels;

function loadImg(file) {
  return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = URL.createObjectURL(file); });
}
// Resize the SHORTER side to `resize`, then centre-crop 224 (matches training/eval preprocessing;
// stretching a non-square phone photo to 224x224 hurts accuracy).
function tensor(img, { normalize, resize }) {
  const S = 224;
  const scale = resize / Math.min(img.width, img.height);
  const sw = Math.max(S, Math.round(img.width * scale));
  const sh = Math.max(S, Math.round(img.height * scale));
  const c = document.createElement("canvas"); c.width = S; c.height = S;
  const ctx = c.getContext("2d");
  ctx.drawImage(img, Math.round((S - sw) / 2), Math.round((S - sh) / 2), sw, sh); // scaled + centre-cropped
  const { data } = ctx.getImageData(0, 0, S, S);
  const M = [0.485, 0.456, 0.406], SD = [0.229, 0.224, 0.225];
  const out = new Float32Array(3 * S * S), N = S * S;
  for (let i = 0; i < N; i++) for (let ch = 0; ch < 3; ch++) {
    let v = data[i * 4 + ch] / 255; if (normalize) v = (v - M[ch]) / SD[ch]; out[ch * N + i] = v;
  }
  return new ort.Tensor("float32", out, [1, 3, S, S]);
}

export async function predictSpeciesOnDevice(file) {
  await ensure();
  const img = await loadImg(file);
  const out = await clsSession.run({ [clsSession.inputNames[0]]: tensor(img, { normalize: false, resize: 224 }) });
  const arr = Array.from(out[clsSession.outputNames[0]].data);          // 15 probabilities
  const order = arr.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const raw = classes[order[0][1]], info = SPECIES_INFO[raw] || NON;
  return {
    name: pretty(raw), raw, confidence: order[0][0], venom: info.venom, toxicity: info.toxicity, antivenom: info.antivenom,
    top5: order.slice(0, 5).map(([p, i]) => ({ name: pretty(classes[i]), raw: classes[i], conf: p })), onDevice: true,
  };
}
export async function predictVenomOnDevice(file) {
  await ensure();
  const img = await loadImg(file);
  const out = await venSession.run({ [venSession.inputNames[0]]: tensor(img, { normalize: true, resize: 232 }) });
  const p = Array.from(out[venSession.outputNames[0]].data);           // [nonven, ven] softmax
  const idx = p[1] >= p[0] ? 1 : 0;
  return { label: idx === 1 ? "Venomous" : "NonVenomous", confidence: p[idx], onDevice: true };
}
