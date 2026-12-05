import { useEffect, useRef, useState } from "react";
import { LANGS, SNQ, TRQ, makeT } from "./i18n";
import { HOSPITALS, RANGERS, distanceKm, guessSpecies } from "./regionData";
import { SarpaLogo, AssistantLogo } from "./Logo";
import { predictSpeciesOnDevice, predictVenomOnDevice, preloadModels, subscribeModelProgress } from "./onnxInfer";

// Resolve backend URLs at runtime so the SAME build works everywhere:
//  • dev (localhost)      → CRA proxy + local Python service
//  • LAN (private IP)     → the laptop that served the page (dispatch + inference over Wi-Fi)
//  • public host (Netlify)→ NO backend; API/INFER are "" so the app runs fully offline/on-device
//    (avoids hanging on a :5000 port that doesn't exist on a static host)
const _host = typeof window !== "undefined" ? window.location.hostname : "localhost";
const _proto = typeof window !== "undefined" ? window.location.protocol : "http:";
const _isLocal = /^(localhost|127\.|\[?::1)/.test(_host);
const _isLan = /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(_host);
const _backend = (_isLocal || _isLan) ? `${_proto}//${_host}` : "";  // real Node backend on localhost OR LAN; "" on a public host ⇒ fully offline/serverless
const INFER = _backend ? `${_backend}:8000` : "";                    // Python service (fallback; on-device ONNX is primary)
const API = _backend ? `${_backend}:5000/api/sarpa` : "";           // Node backend (dispatch); "" ⇒ offline mode
// phone = DEMO placeholder (shared with hospitals on SOS so they can call back); put your own number here to demo a real call
const DEMO_VICTIM = { townName: "Igatpuri (rural Nashik), Maharashtra", latitude: 19.95, longitude: 73.70, district: "Nashik", phone: "+91 00000 00000" };
// BCP-47 speech codes per UI language — the voice assistant speaks in the language chosen on Home.
const VOICE = { English: "en-IN", Hindi: "hi-IN", Marathi: "mr-IN", Bengali: "bn-IN", Telugu: "te-IN", Tamil: "ta-IN", Kannada: "kn-IN" };

function App() {
  const [userType, setUserType] = useState(() => { try { return localStorage.getItem("sarpa_user_type") || "public"; } catch { return "public"; } });
  const [screen, setScreen] = useState(() => { try { return localStorage.getItem("sarpa_user_type") === "hospital" ? "hospital" : "home"; } catch { return "home"; } });
  const [language, setLanguage] = useState("English");
  const t = makeT(language);
  const tq = TRQ[language] || TRQ.English;
  const vlang = VOICE[language] || "en-IN";

  // assistant / emergency flow
  const [astep, setAstep] = useState(null);       // sent | wound | snake | describe | symptoms | bodypart | done
  const [log, setLog] = useState([]);             // chat bubbles {who, text}
  const [snakeCountdown, setSnakeCountdown] = useState(null);
  const [descText, setDescText] = useState("");
  const [descListening, setDescListening] = useState(false);
  const [guesses, setGuesses] = useState(null);
  const [symIdx, setSymIdx] = useState(0);
  const [answers, setAnswers] = useState([]);
  const [bodyPart, setBodyPart] = useState("");
  const [bpListening, setBpListening] = useState(false);

  // shared photo/model state
  const [photo, setPhoto] = useState(null);
  const [photoFile, setPhotoFile] = useState(null);
  const [venomResult, setVenomResult] = useState(null);
  const [speciesResult, setSpeciesResult] = useState(null);
  const [woundImg, setWoundImg] = useState(null);
  const [snakeImg, setSnakeImg] = useState(null);
  const [busy, setBusy] = useState(false);

  // dispatch
  const [incident, setIncident] = useState(null);
  const [incidentId, setIncidentId] = useState(null);
  const [offlineMode, setOfflineMode] = useState(false);
  const [engine, setEngine] = useState(null);
  const [modelProg, setModelProg] = useState(null);   // on-device model download (first visit ~87 MB)
  const radiusKm = 50, offRoad = true;

  // manual Identify + hospital console
  const [detectTab, setDetectTab] = useState("wound");
  const [mPhoto, setMPhoto] = useState(null); const [mFile, setMFile] = useState(null);
  const [mVenom, setMVenom] = useState(null); const [mSpecies, setMSpecies] = useState(null);
  const [nearby, setNearby] = useState(null);
  const [actingHospitalId, setActingHospitalId] = useState("");
  const [hospIncident, setHospIncident] = useState(null);

  // hospital onboarding + antivenom inventory (persisted per device in localStorage)
  const loadLS = (k, d) => { try { const v = JSON.parse(localStorage.getItem(k)); return v ?? d; } catch { return d; } };
  // shared offline incident (same-device dispatch when there's no backend, e.g. a static Netlify deploy)
  const readOffline = () => loadLS("sarpa_offline_incident", null);
  const saveOffline = (inc) => { try { localStorage.setItem("sarpa_offline_incident", JSON.stringify(inc)); } catch {} return inc; };
  const [hospProfile, setHospProfile] = useState(() => loadLS("sarpa_hospital_profile", null));
  const [hospInv, setHospInv] = useState(() => loadLS("sarpa_hospital_inventory", { types: [], log: [] }));
  const [hospTab, setHospTab] = useState("requests");     // requests | inventory
  const [regDistrict, setRegDistrict] = useState("");
  const [regHospId, setRegHospId] = useState("");
  const [invName, setInvName] = useState("Polyvalent ASV (Lyophilised)");
  const [invQty, setInvQty] = useState(10);
  const camRef = useRef(null);
  const chatEndRef = useRef(null);
  const pollRef = useRef(null);
  const lastStatusRef = useRef(null);       // so we announce each dispatch status change once

  useEffect(() => { document.title = "Sarpa Raksha — Snakebite SOS"; }, []);
  useEffect(() => subscribeModelProgress(setModelProg), []);
  // start the model download as soon as the user may need it (Identify, or the SOS assistant)
  useEffect(() => { if (screen === "detect" || screen === "assistant") preloadModels().catch(() => {}); }, [screen]);
  useEffect(() => { try { window.speechSynthesis?.getVoices(); if (window.speechSynthesis) window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices(); } catch {} }, []);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [log, astep, guesses]);
  // coming back to the patient's chat (e.g. from the hospital view) lands on the LATEST message
  useEffect(() => {
    if (screen !== "assistant") return;
    const id = setTimeout(() => chatEndRef.current?.scrollIntoView({ behavior: "auto" }), 50);
    return () => clearTimeout(id);
  }, [screen]);

  // Prefer a calm FEMALE voice in the selected language. Falls back to any in-language voice.
  const pickVoice = (lang) => {
    const vs = window.speechSynthesis.getVoices() || [];
    const base = lang.split("-")[0].toLowerCase();
    const inLang = vs.filter(v => v.lang && v.lang.replace("_", "-").toLowerCase().startsWith(base));
    const pool = inLang.length ? inLang : vs;
    const female = /female|woman|zira|neerja|swara|kalpana|heera|samantha|aria|jenny|salli|joanna|google/i;
    const exact = pool.find(v => v.lang.replace("_", "-").toLowerCase() === lang.toLowerCase() && female.test(v.name));
    return exact || pool.find(v => female.test(v.name)) || pool.find(v => v.lang.replace("_", "-").toLowerCase() === lang.toLowerCase()) || pool[0];
  };
  // Speak in the selected language. We DON'T cancel between lines (that was cutting sentences off);
  // the browser queues them so each finishes. Slower rate + softer pitch = calmer, less robotic.
  const speak = (text, lang = vlang) => {
    try {
      if (!window.speechSynthesis || !text) return;
      const u = new SpeechSynthesisUtterance(text);
      u.lang = lang; u.rate = 0.9; u.pitch = 1.05; u.volume = 1;
      const v = pickVoice(lang); if (v) u.voice = v;
      window.speechSynthesis.speak(u);   // queue — let each line complete
    } catch {}
  };
  const push = (who, text) => setLog(l => [...l, { who, text }]);
  const toThumb = (file, max = 512) => new Promise(res => {
    const img = new Image();
    img.onload = () => { const s = Math.min(1, max / Math.max(img.width, img.height)); const c = document.createElement("canvas");
      c.width = Math.round(img.width * s); c.height = Math.round(img.height * s); c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      try { res(c.toDataURL("image/jpeg", 0.7)); } catch { res(null); } };
    img.onerror = () => res(null); img.src = URL.createObjectURL(file);
  });

  // ---------------- SOS + offline-capable broadcast ----------------
  const startSOS = async () => {
    window.speechSynthesis?.cancel();
    lastStatusRef.current = null;
    setAstep("sent"); setLog([]); setGuesses(null); setDescText(""); setSymIdx(0); setAnswers([]); setBodyPart("");
    setPhoto(null); setPhotoFile(null); setVenomResult(null); setSpeciesResult(null); setWoundImg(null); setSnakeImg(null); setEngine(null);
    setScreen("assistant");
    push("ai", t("sos_sending"));
    await broadcastSOS();
    push("sys", t("sos_sent_badge"));
    // STEP 1: hospitals + forest rangers first, with call buttons, before any photo or question.
    // ({who:"dispatch"} renders the live hospital/ranger panel inside the chat.)
    setLog(l => [...l, { who: "ai", text: t("asst_signal_sent") + " " + t("asst_call_now") }, { who: "dispatch" }]);
    speak(t("asst_signal_sent") + " " + t("asst_call_now"));
    setTimeout(() => {
      push("ai", t("asst_wound_prompt"));
      speak(t("asst_wound_prompt"));
      setAstep("wound");
    }, 3500);
  };

  // Adaptive radius + cap: start small, widen only if fewer than MIN hospitals are eligible,
  // then keep the MAX (8-9) nearest. Eligible = antivenom in stock (not Out) AND ambulance ready.
  const selectCandidates = (lat, lng) => {
    const TIERS = [15, 25, 40, 60], MIN = 5, MAX = 9;
    const all = HOSPITALS.map(h => ({ ...h, distanceKm: +distanceKm(lat, lng, h.latitude, h.longitude).toFixed(1) }))
      .filter(h => h.antivenomStock !== "Out" && h.ambulanceReady)
      .sort((a, b) => a.distanceKm - b.distanceKm);
    let effR = TIERS[0], within = all.filter(h => h.distanceKm <= TIERS[0]);
    for (const r of TIERS) { const w = all.filter(h => h.distanceKm <= r); effR = r; within = w; if (w.length >= MIN) break; }
    return { radiusKm: effR, candidates: within.slice(0, MAX) };
  };

  const broadcastSOS = async () => {
    const venom = { venom: "Venomous", species: "Suspected (SOS)", toxicity: "Unknown — worst case", antivenom: "Polyvalent ASV" };
    const goOffline = () => {
      // OFFLINE fallback — compute the broadcast locally from the bundled hospital list,
      // with an adaptive radius + a cap of the 8-9 nearest (see selectCandidates).
      const sel = selectCandidates(DEMO_VICTIM.latitude, DEMO_VICTIM.longitude);
      const cands = sel.candidates.map(h => ({ hospitalId: h.id, name: h.name, area: h.area, distanceKm: h.distanceKm, antivenomStock: h.antivenomStock, phone: h.phone, response: "pending" }));
      const inc = { id: "offline-" + Date.now(), offline: true, createdAt: new Date().toISOString(), victim: DEMO_VICTIM, radiusKm: sel.radiusKm, offRoad, venom, patient: {},
        status: "BROADCASTING", candidates: cands, ranger: { notified: true, status: "Forest ranger unit alerted (offline)" },
        events: [{ t: new Date().toISOString(), text: `Offline SOS relayed to ${cands.length} hospitals via satellite (simulated)` }] };
      try { localStorage.setItem("sarpa_offline_incident", JSON.stringify(inc)); } catch {}
      setIncident(inc); setIncidentId(inc.id); setOfflineMode(true);
    };
    if (!API) return goOffline();   // public/static host — no backend, run fully offline
    try {
      const r = await fetch(`${API}/dispatch`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...DEMO_VICTIM, radiusKm, offRoad, venom, patient: {} }) });
      if (!r.ok) throw new Error("bad");
      const d = await r.json(); setIncident(d.incident); setIncidentId(d.incident.id); setOfflineMode(false);
    } catch { goOffline(); }
  };

  // stream a partial patient update to the hospital view (online) / local incident (offline)
  const pushPatient = async (partial) => {
    if (!API || offlineMode || !incidentId || incidentId.startsWith("offline-")) {
      setIncident(prev => { const next = prev ? { ...prev, patient: { ...(prev.patient || {}), ...partial } } : prev; if (next) saveOffline(next); return next; });
      return;
    }
    try { const r = await fetch(`${API}/dispatch/${incidentId}/patient`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ patient: partial }) });
      const d = await r.json(); if (d.incident) setIncident(d.incident); } catch {}
  };

  // ---------------- model calls inside the assistant ----------------
  const analyse = async (kind, file) => {
    setBusy(true);
    const thumb = await toThumb(file);
    let data = null, tagKey = "";
    try {                                   // 1) on-device ONNX (offline, no server)
      data = kind === "venom" ? await predictVenomOnDevice(file) : await predictSpeciesOnDevice(file);
      tagKey = "tag_ondevice"; setEngine("on-device AI");
    } catch (e1) {
      if (INFER) try {                      // 2) fall back to the Python service (LAN/dev only)
        const r = await fetch(`${INFER}/predict/${kind}`, { method: "POST", body: file });
        const d = await r.json(); if (d.error) throw new Error(d.error);
        data = d; tagKey = "tag_server"; setEngine("server AI");
      } catch (e2) { data = null; }
    }
    const tagTxt = tagKey ? ` · ${t(tagKey)}` : "";
    const vWord = lbl => (lbl === "Venomous" ? t("venomous") : t("nonvenomous"));
    if (kind === "venom") {
      if (data) { setVenomResult(data);
        const msg = `${t("res_wound")} ${vWord(data.label)} (${Math.round(data.confidence * 100)}%)${tagTxt}.`;
        push("ai", msg); speak(`${t("res_wound")} ${vWord(data.label)}`);
        await pushPatient({ woundPhotoReceived: true, venom: { label: data.label, confidence: data.confidence }, woundImage: thumb }); }
      else { push("ai", "⚠ " + t("res_unavailable")); await pushPatient({ woundPhotoReceived: true, woundImage: thumb }); }
      setWoundImg(thumb); goSnake();
    } else {
      if (data) { setSpeciesResult(data);
        const msg = `${t("res_snake")} ${data.name} — ${vWord(data.venom)} (${Math.round(data.confidence * 100)}%)${tagTxt}.`;
        push("ai", msg); speak(`${t("res_snake")} ${data.name}`);
        await pushPatient({ snakePhotoReceived: true, species: { name: data.name, confidence: data.confidence, venom: data.venom, toxicity: data.toxicity }, snakeImage: thumb }); }
      else { push("ai", "⚠ " + t("res_unavailable")); await pushPatient({ snakePhotoReceived: true, snakeImage: thumb }); }
      setSnakeImg(thumb); goSymptoms();
    }
    setBusy(false);
  };

  const onCam = (kind) => (e) => {
    const f = e.target.files?.[0]; if (!f) return;
    // put the photo INLINE in the conversation at the moment it's sent, so it stays in order
    // (previously it was a floating bubble that always rendered at the bottom, so the snake photo
    //  appeared to jump below later questions).
    setLog(l => [...l, { who: "user", img: URL.createObjectURL(f) }]);
    analyse(kind, f);
  };

  // Bite is unreachable (e.g. on the back) — skip the wound photo and continue with the snake step.
  const skipWound = () => {
    push("user", t("asst_skip_wound"));
    pushPatient({ woundPhotoReceived: false });
    goSnake();
  };
  const goSnake = () => {
    setPhoto(null); setPhotoFile(null); setAstep("snake");
    push("ai", t("asst_snake_prompt"));
    speak(t("asst_snake_prompt"));
  };
  const goDescribe = () => { setSnakeCountdown(null); setAstep("describe"); push("ai", t("asst_describe_prompt")); speak(t("asst_describe_prompt")); };
  // The AI generates the likely snakes itself (from the description + local Forest Dept. sightings)
  // and shows them as its own chat reply — the user does NOT pick one. It then moves to symptoms.
  // Only species that match at least one described trait are shown (ranked by Eq. 1). With no
  // description, or one that matches nothing, NO snake is guessed — the district sightings prior
  // alone must never produce a list (that was the "static suggestions" bug).
  const doGuess = () => {
    const txt = descText.trim();
    const noGuess = (userMsg, aiKey, patient) => {
      setGuesses([]);                                   // [] hides the describe input
      push("user", userMsg); push("ai", t(aiKey)); speak(t(aiKey));
      pushPatient(patient);
      setTimeout(() => goSymptoms(), 1600);
    };
    if (!txt) return noGuess(t("asst_skip_desc"), "asst_no_desc", { descriptionText: null, guesses: null });
    const g = guessSpecies(txt, DEMO_VICTIM.district).filter(x => x.matched.length > 0);
    if (!g.length) return noGuess(txt, "asst_no_match", { descriptionText: txt, guesses: null });
    setGuesses(g);
    push("user", txt);
    setLog(l => [...l, { who: "ai", text: t("asst_guesses_head") }, { who: "guesses", guesses: g }]);
    speak(t("asst_guesses_head"));
    pushPatient({ descriptionText: txt, guesses: g.map(x => x.name),
      species: { name: g[0].name + " (from description)", confidence: g[0].score, venom: g[0].venom, toxicity: g[0].toxicity } });
    setTimeout(() => goSymptoms(), 1600);
  };
  const goSymptoms = () => {
    setSnakeCountdown(null); setSymIdx(0); setAnswers([]); setAstep("symptoms");
    push("ai", t("asst_symptoms_prompt"));
    speak(t("asst_symptoms_prompt"));
    const q0 = tq[0].q;
    setTimeout(() => { push("ai", q0); speak(q0); }, 900);
  };
  const answerSym = (idx) => {
    const next = [...answers, idx]; setAnswers(next);
    push("user", tq[symIdx].a[idx]);
    if (symIdx === tq.length - 1) {
      setAstep("bodypart"); const bq = t("bodypart_title"); push("ai", bq); speak(bq);
    } else {
      const ni = symIdx + 1; setSymIdx(ni);
      const nq = tq[ni].q; push("ai", nq); speak(nq);
    }
  };
  const finishBody = () => {
    const sym = TRQ.English.map((q, i) => ({ q: q.q, a: q.a[answers[i]] })).filter(x => x.a);
    pushPatient({ symptoms: sym, bodyPart: bodyPart.trim() || null });
    push("user", bodyPart || "(body part)");
    setAstep("done");
    push("ai", t("asst_details_sent") + " " + t("asst_done_prompt"));
    speak(t("asst_details_sent") + " " + t("asst_done_prompt"));
    push("ai", t("asst_forest_call"));      // remind to call rangers (1926) if stuck in a forest
    speak(t("asst_forest_call"));
  };
  const listen = (setText, setFlag, lang = "en-IN") => {
    const R = window.SpeechRecognition || window.webkitSpeechRecognition;
    // Mobile browsers only allow the microphone on a SECURE origin (https or localhost). Over plain
    // Wi-Fi http the API is blocked and would fail silently, so tell the user to type instead.
    if (!R || !window.isSecureContext) { push("ai", t("voice_unavailable")); return; }
    let r; try { r = new R(); } catch { push("ai", t("voice_unavailable")); return; }
    r.lang = lang; r.interimResults = false; r.maxAlternatives = 1;
    r.onstart = () => setFlag(true); r.onend = () => setFlag(false);
    r.onerror = () => { setFlag(false); push("ai", t("voice_unavailable")); };
    r.onresult = e => setText(e.results[0][0].transcript);
    try { r.start(); } catch { setFlag(false); push("ai", t("voice_unavailable")); }
  };

  // auto-open the camera when the assistant reaches the wound step (best-effort; browsers
  // may require a tap, so the "Open camera" button is always available too)
  useEffect(() => {
    if (astep === "wound") { const id = setTimeout(() => { try { camRef.current?.click(); } catch {} }, 500); return () => clearTimeout(id); }
  }, [astep]);

  // 15-second snake window in the assistant
  useEffect(() => {
    if (astep !== "snake") { setSnakeCountdown(null); return; }
    const deadline = Date.now() + 15000; setSnakeCountdown(15);
    const iv = setInterval(() => {
      const rem = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      setSnakeCountdown(rem);
      if (rem <= 0) { clearInterval(iv); goDescribe(); }
    }, 250);
    return () => clearInterval(iv);
  }, [astep]); // eslint-disable-line

  // poll incident (assistant/done) + hospital console — backend when available, else shared localStorage
  useEffect(() => {
    clearInterval(pollRef.current);
    const isOffline = !API || offlineMode || (incidentId && incidentId.startsWith("offline-"));
    if (screen === "assistant" && incidentId) {
      if (isOffline) pollRef.current = setInterval(() => { const inc = readOffline(); if (inc) setIncident(inc); }, 1200);
      else pollRef.current = setInterval(async () => { try { const r = await fetch(`${API}/dispatch/${incidentId}`); const d = await r.json(); if (d.incident) setIncident(d.incident); } catch {} }, 1600);
    } else if (screen === "hospital") {
      if (!API || offlineMode) pollRef.current = setInterval(() => { const inc = readOffline(); setHospIncident(prev => inc || prev); }, 1200);
      else pollRef.current = setInterval(async () => { try { const r = await fetch(`${API}/dispatch/active`); const d = await r.json(); const list = d.incidents || []; setHospIncident(prev => (list.length ? list[0] : prev)); } catch {} }, 1500);
    }
    return () => clearInterval(pollRef.current);
  }, [screen, incidentId, offlineMode]); // eslint-disable-line

  // announce dispatch progress back into the victim's chat, once per status change
  // (at ANY point after SOS — a hospital may accept while the victim is still answering)
  useEffect(() => {
    if (!incident || !astep) return;
    const s = incident.status;
    if (!s || s === lastStatusRef.current) return;
    const h = incident.candidates?.find(c => c.hospitalId === incident.acceptedHospitalId);
    const hn = h ? h.name : "—";
    if (s === "ACCEPTED") {
      lastStatusRef.current = s;
      const msg = t("asst_accepted").replace("{h}", hn);
      push("ai", msg); speak(msg);
    } else if (s === "AMBULANCE_CONFIRMED" || s === "CONNECTED") {
      lastStatusRef.current = s;
      const msg = t("asst_enroute").replace("{h}", hn);
      push("ai", msg + (h && h.phone ? ` (${h.phone})` : "")); speak(msg);
      // repeat the live "Connected" card at the end of the chat so the victim doesn't have to scroll up
      setLog(l => [...l, { who: "dispatch" }]);
    }
  }, [incident, astep]); // eslint-disable-line

  // manual Identify
  const mHandle = e => { const f = e.target.files?.[0]; if (!f) return; setMPhoto(URL.createObjectURL(f)); setMFile(f); if (detectTab === "snake") setMSpecies(null); else setMVenom(null); };
  const mRun = async (kind) => {
    if (!mFile) return; setBusy(true);
    let d = null;
    try {                                   // 1) on-device ONNX (works on any static host, offline)
      d = kind === "venom" ? await predictVenomOnDevice(mFile) : await predictSpeciesOnDevice(mFile);
    } catch (e1) {
      if (INFER) try {                      // 2) fall back to the Python service (LAN/dev only)
        const r = await fetch(`${INFER}/predict/${kind}`, { method: "POST", body: mFile }); d = await r.json(); if (d.error) throw new Error(d.error);
      } catch (e2) { d = null; }
    }
    setBusy(false);
    if (!d) return alert(t("res_unavailable"));
    if (kind === "venom") setMVenom(d); else setMSpecies(d);
  };
  const detectHospitals = async () => {
    try { const r = await fetch(`${API}/hospitals?latitude=${DEMO_VICTIM.latitude}&longitude=${DEMO_VICTIM.longitude}`); const d = await r.json(); setNearby(d.hospitals || []); }
    catch { setNearby(HOSPITALS.map(h => ({ ...h, distanceKm: +distanceKm(DEMO_VICTIM.latitude, DEMO_VICTIM.longitude, h.latitude, h.longitude).toFixed(1) })).sort((a, b) => a.distanceKm - b.distanceKm)); }
  };
  useEffect(() => { if (screen === "hospitals" && nearby === null) detectHospitals(); }, [screen]); // eslint-disable-line
  const hospIsOffline = () => !API || offlineMode || (hospIncident && (hospIncident.offline || String(hospIncident.id).startsWith("offline-")));
  const incidentVenomous = (inc) => {
    const p = inc?.patient || {};
    return p.venom?.label === "Venomous" || p.species?.venom === "Venomous" || inc?.venom?.venom === "Venomous";
  };
  // ---- priority for the hospital the victim calls (docs/DISPATCH_PRIORITY_LOGIC.md; same rules as backend) ----
  const PRIORITY_WINDOW_MS = 2 * 60 * 1000;
  const prioActive = (inc) => {
    if (!inc || !inc.priorityHospitalId || inc.status !== "BROADCASTING") return false;
    const c = inc.candidates?.find(x => x.hospitalId === inc.priorityHospitalId);
    return !!c && c.response === "pending" && Date.now() - Date.parse(inc.priorityAt) < PRIORITY_WINDOW_MS;
  };
  const prioLeft = (inc) => { const s = Math.max(0, Math.ceil((PRIORITY_WINDOW_MS - (Date.now() - Date.parse(inc.priorityAt))) / 1000)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
  const prioOpened = (inc) => inc?.status === "BROADCASTING" && (inc.priorityReleased || (inc.priorityHospitalId && !prioActive(inc)));
  // victim tapped "Call" on an alerted hospital: the first one called gets priority (the tel: link still dials)
  const callHospital = async (hospitalId) => {
    if (!incident || incident.status !== "BROADCASTING") return;
    if (!API || offlineMode || String(incidentId).startsWith("offline-")) {
      const inc = readOffline() || incident; const c = inc.candidates.find(x => x.hospitalId === hospitalId);
      if (c && !prioActive(inc) && c.response === "pending") { inc.priorityHospitalId = hospitalId; inc.priorityAt = new Date().toISOString(); inc.priorityReleased = false; saveOffline(inc); setIncident({ ...inc }); }
      return;
    }
    try { const r = await fetch(`${API}/dispatch/${incidentId}/call`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hospitalId }) });
      const d = await r.json(); if (d.incident) setIncident(d.incident); } catch {}
  };
  const hospitalRespond = async (action) => {
    if (!hospIncident || !actingHospitalId) return;
    if (hospIsOffline()) {                       // same-device dispatch, no backend — same priority rules
      const inc = readOffline(); if (!inc) return;
      const c = inc.candidates.find(x => x.hospitalId === actingHospitalId); if (!c) return;
      if (action === "accept") {
        if (prioActive(inc) && inc.priorityHospitalId !== actingHospitalId) { alert(t("h_prio_blocked")); return; }
        logCase(actingHospitalId, incidentVenomous(hospIncident));
        c.response = "accepted"; inc.status = "ACCEPTED"; inc.acceptedHospitalId = actingHospitalId; inc.candidates.forEach(x => { if (x.hospitalId !== actingHospitalId && x.response === "pending") x.response = "closed"; });
      } else {
        c.response = "denied";
        if (inc.priorityHospitalId === actingHospitalId) { inc.priorityHospitalId = null; inc.priorityAt = null; inc.priorityReleased = true; }
      }
      saveOffline(inc); setHospIncident({ ...inc }); return;
    }
    const r = await fetch(`${API}/dispatch/${hospIncident.id}/respond`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hospitalId: actingHospitalId, action }) }); const d = await r.json();
    if (r.status === 409) { alert(d.message); if (d.incident) setHospIncident(d.incident); return; }
    if (action === "accept") logCase(actingHospitalId, incidentVenomous(hospIncident));
    setHospIncident(d.incident);
  };
  const hospitalConfirm = async () => {
    if (!hospIncident) return;
    if (hospIsOffline()) {
      const inc = readOffline(); if (!inc) return;
      inc.status = "CONNECTED"; inc.ambulanceConfirmed = true;
      saveOffline(inc); setHospIncident({ ...inc }); return;
    }
    const r = await fetch(`${API}/dispatch/${hospIncident.id}/confirm-ambulance`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hospitalId: hospIncident.acceptedHospitalId }) }); const d = await r.json(); setHospIncident(d.incident);
  };

  // ---------------- hospital onboarding + antivenom inventory ----------------
  const DISTRICTS = [...new Set(HOSPITALS.map(h => h.district))].sort();
  const hospitalsIn = d => HOSPITALS.filter(h => h.district === d);
  const genSRID = (h) => {                                   // stable per-hospital Sarpa Raksha ID
    let x = 0; for (const c of h.id) x = (x * 31 + c.charCodeAt(0)) >>> 0;
    const dc = (h.district || "IND").slice(0, 3).toUpperCase();
    return `SR-MH-${dc}-${String(x % 10000).padStart(4, "0")}`;
  };
  // Nashik hospitals are PRE-REGISTERED in the bundled database (regionData.js): each has a baked
  // Sarpa Raksha ID + antivenom inventory. Signing in loads that data.
  const doSignIn = (h, tab = "inventory") => {
    if (!h) return;
    const p = { srid: h.srid || genSRID(h), hospitalId: h.id, name: h.name, district: h.district, area: h.area,
      latitude: h.latitude, longitude: h.longitude, phone: h.phone, registeredAt: new Date().toISOString() };
    try { localStorage.setItem("sarpa_hospital_profile", JSON.stringify(p)); } catch {}
    setHospProfile(p); setActingHospitalId(h.id);
    const inv = { types: (h.antivenomTypes || [{ name: "Polyvalent ASV (Lyophilised)", qty: 0 }]).map(x => ({ ...x })), log: [] };
    persistInv(inv);
    setHospTab(tab);
  };
  const registerHospital = () => doSignIn(HOSPITALS.find(x => x.id === regHospId), "inventory");
  // tapping a hospital in the alerted list = act as that hospital, landing on the case report
  const signInAsCandidate = (c) => doSignIn(HOSPITALS.find(x => x.id === c.hospitalId), "requests");

  // switch between Public (citizen) and Hospital user profiles — the active incident/session persists
  const switchUser = (type) => {
    setUserType(type); try { localStorage.setItem("sarpa_user_type", type); } catch {}
    // returning to Public resumes the citizen's in-progress / finished SOS chat, else Home
    setScreen(type === "hospital" ? "hospital" : (astep ? "assistant" : "home"));
    window.speechSynthesis?.cancel();
  };
  // per-hospital accepted-case log (localStorage) → weekly / monthly venomous counts
  const logCase = (hospitalId, venomous) => {
    try { const k = "sarpa_cases_" + hospitalId; const list = JSON.parse(localStorage.getItem(k) || "[]");
      list.unshift({ t: new Date().toISOString(), venomous: !!venomous }); localStorage.setItem(k, JSON.stringify(list.slice(0, 200))); } catch {}
  };
  const caseStats = (hospitalId) => {
    try { const list = JSON.parse(localStorage.getItem("sarpa_cases_" + hospitalId) || "[]"); const now = Date.now();
      const wk = list.filter(c => c.venomous && now - new Date(c.t) < 7 * 864e5).length;
      const mo = list.filter(c => c.venomous && now - new Date(c.t) < 30 * 864e5).length;
      return { wk, mo, total: list.length };
    } catch { return { wk: 0, mo: 0, total: 0 }; }
  };
  const signOutHospital = () => { try { localStorage.removeItem("sarpa_hospital_profile"); localStorage.removeItem("sarpa_hospital_inventory"); } catch {} setHospProfile(null); setHospInv({ types: [], log: [] }); setRegDistrict(""); setRegHospId(""); };
  const persistInv = (next) => { setHospInv(next); try { localStorage.setItem("sarpa_hospital_inventory", JSON.stringify(next)); } catch {} };
  const addAntivenom = () => {
    const name = invName.trim(); const qty = Math.max(0, parseInt(invQty) || 0); if (!name) return;
    const types = [...hospInv.types];
    const i = types.findIndex(t => t.name.toLowerCase() === name.toLowerCase());
    if (i >= 0) types[i] = { ...types[i], qty: types[i].qty + qty }; else types.push({ name, qty });
    const log = [{ t: new Date().toISOString(), name, delta: qty, note: "stock entry" }, ...hospInv.log].slice(0, 40);
    persistInv({ types, log }); setInvQty(10);
  };
  const adjustStock = (idx, delta) => {
    const types = hospInv.types.map((t, i) => i === idx ? { ...t, qty: Math.max(0, t.qty + delta) } : t);
    const log = [{ t: new Date().toISOString(), name: hospInv.types[idx].name, delta, note: delta > 0 ? "entry" : "exit (vial used)" }, ...hospInv.log].slice(0, 40);
    persistInv({ types, log });
  };
  const invTotal = () => hospInv.types.reduce((s, t) => s + t.qty, 0);
  const invStatus = () => { const n = invTotal(); return n === 0 ? "Out" : n < 10 ? "Low" : "Stocked"; };
  const fmtTime = iso => { try { return new Date(iso).toLocaleString(language === "Hindi" ? "hi-IN" : [], { dateStyle: "medium", timeStyle: "short" }); } catch { return "—"; } };
  const timeAgo = iso => { try { const m = Math.max(0, Math.round((Date.now() - new Date(iso)) / 60000));
    if (language === "Hindi") return m < 1 ? "अभी" : m < 60 ? `${m} मिनट पहले` : `${Math.floor(m / 60)} घंटे ${m % 60} मिनट पहले`;
    return m < 1 ? "just now" : m < 60 ? `${m} min ago` : `${Math.floor(m / 60)} h ${m % 60} min ago`; } catch { return ""; } };
  // Hindi display helpers (translate stock word, hospital-type prefix, and the area "Nashik")
  const stockWord = (s) => s === "Stocked" ? t("st_stocked") : s === "Low" ? t("st_low") : s === "Out" ? t("st_out") : s;
  const HOSP_HI = [["Rural Hospital", "ग्रामीण अस्पताल"], ["District Hospital", "जिला अस्पताल"], ["General Hospital", "सामान्य अस्पताल"], ["Sub-Dist Hospital", "उप-जिला अस्पताल"]];
  const hospName = (name) => { if (language !== "Hindi" || !name) return name; let n = name; for (const [en, hi] of HOSP_HI) if (n.startsWith(en)) { n = hi + n.slice(en.length); break; } return n.replace("Nashik", "नासिक"); };
  const areaHi = (a) => (language === "Hindi" && a === "Nashik") ? "नासिक" : a;
  const townHi = (s) => language !== "Hindi" ? s : (s || "").replace("Igatpuri", "इगतपुरी").replace("rural", "ग्रामीण").replace("Nashik", "नासिक").replace("Maharashtra", "महाराष्ट्र");
  // a registered hospital always acts as ITSELF (no confusing "acting as" picker)
  useEffect(() => { if (hospProfile) setActingHospitalId(hospProfile.hospitalId); }, [hospProfile, hospIncident]); // eslint-disable-line

  const ModelBar = () => {
    if (!modelProg || modelProg.status === "idle" || modelProg.status === "ready") return null;
    if (modelProg.status === "error") return <div className="modelbar err">⚠ {t("models_error")} <button className="text-button" onClick={() => preloadModels().catch(() => {})}>{t("models_retry")}</button></div>;
    const pct = Math.min(100, Math.round(100 * modelProg.loaded / (modelProg.total || 1)));
    return <div className="modelbar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
      <div className="mbtxt"><span>{t("models_loading")}</span><b>{pct}% · {(modelProg.loaded / 1e6).toFixed(0)}/{(modelProg.total / 1e6).toFixed(0)} MB</b></div>
      <div className="mbtrack"><i style={{ width: `${pct}%` }} /></div></div>;
  };
  const StatusBadge = ({ s }) => { const m = { BROADCASTING: [t("st_broadcasting"), "b"], ACCEPTED: [t("st_accepted"), "a"], AMBULANCE_CONFIRMED: [t("st_amb"), "c"], CONNECTED: [t("st_connected"), "c"], CANCELLED: [t("st_cancelled"), "x"] }; const [txt, cls] = m[s] || [s, "b"]; return <span className={`dstatus ${cls}`}>{txt}</span>; };

  const Header = () => <header className="app-header">
    <button className="brand" onClick={() => { window.speechSynthesis?.cancel(); setScreen(userType === "hospital" ? "hospital" : "home"); }}><SarpaLogo size={22} /><b>Sarpa Raksha</b></button>
    <button className={`usertoggle ${userType}`} onClick={() => switchUser(userType === "public" ? "hospital" : "public")} title="Switch user type">
      {userType === "public" ? "👤" : "🏥"}<span>{userType === "public" ? t("role_public") : t("role_hospital")}</span>
    </button>
    <select className="langsel" value={language} onChange={e => setLanguage(e.target.value)} aria-label="Language">
      {Object.entries(LANGS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
    </select>
  </header>;

  // Bottom nav depends on the user profile: Public = citizen tools (no hospital); Hospital = console tabs.
  const Nav = () => userType === "hospital" ? <nav className="bottom-nav">
    <button className={screen === "hospital" && hospTab === "requests" ? "active" : ""} onClick={() => { setScreen("hospital"); setHospTab("requests"); }}>📋<small>{t("nav_cases")}</small></button>
    <button className={screen === "hospital" && hospTab === "inventory" ? "active" : ""} onClick={() => { setScreen("hospital"); setHospTab("inventory"); }}>💉<small>{t("nav_inventory")}</small></button>
    <button onClick={() => switchUser("public")}>👤<small>{t("nav_public")}</small></button>
  </nav> : <nav className="bottom-nav">
    <button className={screen === "home" ? "active" : ""} onClick={() => setScreen("home")}>⌂<small>{t("nav_home")}</small></button>
    <button className={screen === "detect" ? "active" : ""} onClick={() => setScreen("detect")}>⌕<small>{t("nav_identify")}</small></button>
    <button className={screen === "hospitals" ? "active" : ""} onClick={() => setScreen("hospitals")}>⌖<small>{t("nav_locate")}</small></button>
  </nav>;

  const ranger = RANGERS[DEMO_VICTIM.district] || null;
  const pillWord = (r) => r === "pending" ? t("pill_notified") : r === "accepted" ? t("pill_accepted") : r === "denied" ? t("pill_denied") : t("pill_closed");
  const Dispatch = () => incident ? <div className="dispatchbox">
    <div className="dhead"><b>{offlineMode ? "🛰 " + t("offline_sos") : "📡 " + t("sos_broadcast")}</b><StatusBadge s={incident.status} /></div>
    <div className="transmit">{offlineMode ? t("satellite_relay") : `${t("broadcast_within")} ${incident.radiusKm} ${t("km")}`} · {t("rangers_alerted")}</div>
    {incident.status === "CONNECTED" ? (() => { const h = incident.candidates.find(c => c.hospitalId === incident.acceptedHospitalId); return h ? <div className="connected"><div className="cbig">{t("connected_big")}</div><h3>{hospName(h.name)}</h3><p>{areaHi(h.area)} · {h.distanceKm} {t("km")}</p><a className="call" href={`tel:${(h.phone || "").replace(/\s/g, "")}`}>☎ {h.phone} · {t("demo_number")}</a><p className="wait">{t("amb_enroute")}</p></div> : null; })()
      : <><p className="sync">{t("notifying_pre")} {incident.candidates.length} {t("notifying_post")}</p>
        <div className="hospital-list">{incident.candidates.slice(0, 9).map(c => <article key={c.hospitalId} className={`cand ${c.response}`}><div><h3>{hospName(c.name)}</h3><p>{areaHi(c.area)} · {c.distanceKm} {t("km")} · {stockWord(c.antivenomStock)}</p>{c.phone && <a className="callmini" href={`tel:${c.phone.replace(/\s/g, "")}`} onClick={() => callHospital(c.hospitalId)}>☎ {c.phone} · {t("demo_number")}</a>}</div><span className={`pill ${c.response} ${prioActive(incident) && incident.priorityHospitalId === c.hospitalId ? "prio" : ""}`}>{prioActive(incident) && incident.priorityHospitalId === c.hospitalId ? t("pill_priority") : pillWord(c.response)}</span></article>)}</div></>}
    {ranger && <div className="rangerbox"><div><small>🌲 {ranger.name}</small><b>{t("ranger_box_alerted")}</b></div><a className="rcall" href={`tel:${ranger.phone}`}>☎ {ranger.phone}<small>{t("demo_number")}</small></a></div>}
  </div> : null;

  // During the SOS/assistant flow the bottom nav is hidden so a stray tap can't kill the
  // in-progress emergency; it returns once symptoms + body part are done.
  const navHidden = screen === "assistant" && astep && astep !== "done";
  return <main className={`app ${navHidden ? "nonav" : ""}`}><Header />
    {/* ---------------- HOME (SOS) ---------------- */}
    {screen === "home" && <section className="page homehero">
      <div className="offbadge"><i />{t("offline_ready")}</div>
      <div className="herologo"><SarpaLogo size={92} /></div>
      <button className="sos" onClick={startSOS}>
        <span className="sosring" /><span className="soscore">SOS</span>
      </button>
      <h1 className="sostitle">{t("sos_title")}</h1>
      <p className="sossub">{t("sos_sub")}</p>
      <div className="quickrow">
        <button onClick={() => setScreen("detect")}>⌕ {t("nav_identify")}</button>
        <button onClick={() => setScreen("hospitals")}>⌖ {t("nav_locate")}</button>
      </div>
    </section>}

    {/* ---------------- ASSISTANT (emergency flow) ---------------- */}
    {screen === "assistant" && <section className="page assistant">
      <div className="asst-top"><AssistantLogo size={30} /><div><b>{t("asst_title")}</b><small>{engine || (offlineMode ? "offline · satellite" : "online")}</small></div><StatusBadge s={incident?.status || "BROADCASTING"} /></div>
      <div className="chatlog">
        {log.map((m, i) => m.who === "dispatch"
          ? <div key={i} className="done-dispatch"><Dispatch /></div>
          : m.who === "guesses"
          ? <div key={i} className="bubble ai guessbubble"><AssistantLogo size={18} /><div className="glist">{m.guesses.map((g, j) => <div key={j} className={`gline ${g.venom === "Venomous" ? "ven" : ""}`}><b>{j + 1}. {g.name}</b><span className="gtag">{g.venom}</span><small>{g.toxicity} · Forest Dept. sightings: {g.sightings}{g.matched.length ? ` · matches: ${g.matched.slice(0, 3).join(", ")}` : ""}</small></div>)}</div></div>
          : m.img
          ? <div key={i} className="bubble user photobubble"><img className="chatphoto" src={m.img} alt="sent" /></div>
          : <div key={i} className={`bubble ${m.who}`}>{m.who === "ai" && <AssistantLogo size={18} />}<span>{m.text}</span></div>)}
        <div ref={chatEndRef} />
      </div>

      {astep !== "done" && <div className="asst-input">
        {astep === "wound" && <>
          <div className="camrow">
            <label className="cambtn primary"><span>📷</span>{t("asst_open_camera")}<input ref={camRef} type="file" accept="image/*" capture="environment" onChange={onCam("venom")} /></label>
            <label className="cambtn"><span>🖼</span>{t("asst_upload")}<input type="file" accept="image/*" onChange={onCam("venom")} /></label>
          </div>
          <button className="cambtn skipbtn" onClick={skipWound}><span>⏭</span>{t("asst_skip_wound")}</button>
        </>}
        {astep === "snake" && <>
          <div className="snaketimer"><div className="tcount"><b>{snakeCountdown ?? 15}</b>s — {t("asst_snake_prompt")}</div></div>
          <div className="camrow">
            <label className="cambtn primary"><span>📷</span>{t("asst_open_camera")}<input type="file" accept="image/*" capture="environment" onChange={onCam("species")} /></label>
            <label className="cambtn"><span>🖼</span>{t("asst_upload")}<input type="file" accept="image/*" onChange={onCam("species")} /></label>
          </div>
          <button className="cambtn skipbtn" onClick={goDescribe}><span>⏭</span>{t("asst_skip")}</button>
        </>}
        {astep === "describe" && !guesses && <>
          <div className="bodypart-in">
            <input value={descText} onChange={e => setDescText(e.target.value)} placeholder={t("asst_describe_ph")} />
            <button className={descListening ? "mic on" : "mic"} onClick={() => listen(setDescText, setDescListening, vlang)}>{descListening ? "●" : "🎙"}</button>
          </div>
          <button className={descText.trim() ? "primary wide" : "wide"} onClick={doGuess}>{descText.trim() ? t("asst_get_guesses") : t("asst_skip_desc")}</button>
        </>}
        {astep === "symptoms" && <div className="options">{tq[symIdx].a.map((a, idx) => <button key={idx} onClick={() => answerSym(idx)}>{a}<strong>›</strong></button>)}</div>}
        {astep === "bodypart" && <>
          <div className="bodypart-in">
            <input value={bodyPart} onChange={e => setBodyPart(e.target.value)} placeholder={t("bodypart_ph")} />
            <button className={bpListening ? "mic on" : "mic"} onClick={() => listen(setBodyPart, setBpListening, vlang)}>{bpListening ? "●" : "🎙"}</button>
          </div>
          <div className="chips">{[["Right foot", "दायाँ पैर"], ["Left foot", "बायाँ पैर"], ["Right hand", "दायाँ हाथ"], ["Left hand", "बायाँ हाथ"], ["Right leg", "दाहिनी टाँग"], ["Left leg", "बायीं टाँग"]].map(([en, hi]) => { const lbl = language === "Hindi" ? hi : en; return <button key={en} onClick={() => setBodyPart(lbl)}>{lbl}</button>; })}</div>
          <button className="primary wide" onClick={finishBody} disabled={!bodyPart.trim()}>{t("cont")}</button>
        </>}
        <ModelBar />
        {busy && <p className="muted centered">{t("analysing")}</p>}
      </div>}
    </section>}

    {/* ---------------- IDENTIFY (manual) ---------------- */}
    {screen === "detect" && <section className="page"><button className="back" onClick={() => setScreen("home")}>{t("back")}</button>
      <div className="eyebrow">{t("detect_eyebrow")}</div><h2>{t("detect_title")}</h2>
      <ModelBar />
      <div className="tabs">
        <button className={detectTab === "wound" ? "selected" : ""} onClick={() => { setDetectTab("wound"); setMPhoto(null); setMFile(null); }}>{t("tab_wound")}</button>
        <button className={detectTab === "snake" ? "selected" : ""} onClick={() => { setDetectTab("snake"); setMPhoto(null); setMFile(null); }}>{t("tab_snake")}</button>
      </div>
      <label className="camera-well">{mPhoto ? <img src={mPhoto} alt="Selected" /> : <><span>⌁</span><b>{t("take_photo")}</b><small>{t("take_photo_sub")}</small></>}<input type="file" accept="image/*" capture="environment" onChange={mHandle} /></label>
      {detectTab === "wound" ? <>
        <button className="primary wide" onClick={() => mRun("venom")} disabled={!mFile || busy}>{busy ? t("analysing") : t("analyse_wound")}</button>
        {mVenom && <div className={`id-card ${mVenom.label === "Venomous" ? "danger" : ""}`}><span>🩹</span><div><small>EfficientNetV2-S</small><h3>{mVenom.label}</h3><p>{Math.round(mVenom.confidence * 100)}%</p></div></div>}
      </> : <>
        <button className="primary wide" onClick={() => mRun("species")} disabled={!mFile || busy}>{busy ? t("analysing") : t("identify_snake_btn")}</button>
        {mSpecies && <div className="id-card"><span>🐍</span><div><small>YOLO11n-cls species</small><h3>{mSpecies.name}</h3><p>{mSpecies.venom} · {Math.round(mSpecies.confidence * 100)}%</p></div></div>}
      </>}
      <p className="muted centered">For a real bite, press the red SOS on Home.</p>
    </section>}

    {/* ---------------- LOCATE ---------------- */}
    {screen === "hospitals" && <section className="page hospitals"><button className="back" onClick={() => setScreen("home")}>{t("back")}</button>
      <div className="eyebrow">{t("locate_eyebrow")}</div><h2>{t("locate_title")}</h2>
      <p className="sync">◉ {DEMO_VICTIM.townName}</p>
      {nearby === null ? <p className="muted">Detecting hospitals…</p> : (() => { const inR = nearby.filter(h => h.distanceKm != null && h.distanceKm <= radiusKm); const elig = inR.filter(h => h.antivenomStock !== "Out" && h.ambulanceReady);
        return <><p className="sync">{inR.length} within {radiusKm} km · <b style={{ color: "var(--sage)" }}>{elig.length} {t("ready")}</b></p>
          <div className="hospital-list">{inR.slice(0, 12).map(h => { const ready = h.antivenomStock !== "Out" && h.ambulanceReady; return <article key={h.id} className={ready ? "" : "dim"}><div><h3>{h.name}</h3><p>{h.area} · {h.distanceKm} km</p><small>🚑 {h.ambulanceReady ? "Ambulance ready" : "No ambulance"} · ☎ {h.phone}</small></div><span className={`stock ${h.antivenomStock === "Stocked" ? "good" : h.antivenomStock === "Out" ? "" : "low"}`}>● {h.antivenomStock}</span></article>; })}</div></>; })()}
      <button className="sos-inline" onClick={startSOS}>🚨 {t("sos_title")}</button>
    </section>}

    {/* ---------------- HOSPITAL CONSOLE ---------------- */}
    {screen === "hospital" && <section className="page hospitalconsole">{userType !== "hospital" && <button className="back" onClick={() => setScreen("home")}>{t("back")}</button>}
      {!hospProfile ? (hospIncident ? <>
        {/* ---- ALERTED HOSPITALS: pick yours to respond ---- */}
        <div className="eyebrow">{t("h_alert_eyebrow")}</div><h2>{t("h_alerted_title")}</h2>
        <div className="reporttime">🕐 {t("h_reported_by")} <b>{fmtTime(hospIncident.createdAt || hospIncident.events?.[0]?.t)}</b> · {timeAgo(hospIncident.createdAt || hospIncident.events?.[0]?.t)}</div>
        <div className="dhead"><h3>{townHi(hospIncident.victim.townName)}</h3><StatusBadge s={hospIncident.status} /></div>
        <p className="sync">{hospIncident.candidates.length} {t("h_alerted_sub")}</p>
        <div className="hospital-list">{hospIncident.candidates.map(c => <article key={c.hospitalId} className={`cand pick ${c.response}`} onClick={() => signInAsCandidate(c)}>
          <div><h3>{hospName(c.name)}</h3><p>{areaHi(c.area)} · {c.distanceKm} {t("km")} · {stockWord(c.antivenomStock)}</p>{c.phone && <span className="callmini">☎ {c.phone}</span>}</div>
          <span className={`pill ${c.response} ${prioActive(hospIncident) && hospIncident.priorityHospitalId === c.hospitalId ? "prio" : ""}`}>{c.response === "accepted" ? t("pill_accepted") : c.response === "denied" ? t("pill_denied") : c.response === "closed" ? t("pill_closed") : prioActive(hospIncident) && hospIncident.priorityHospitalId === c.hospitalId ? t("pill_priority") : t("h_tap_act")}</span></article>)}</div>
        {incidentId && <button className="topatient" onClick={() => switchUser("public")}>{t("h_back_patient")}</button>}
      </> : <>
        {/* ---- no active alert → hospital sign-in (Nashik hospitals are pre-registered) ---- */}
        <div className="eyebrow">{t("h_signin_eyebrow")}</div><h2>{t("h_signin_title")}</h2>
        <p className="muted">{t("h_signin_desc")}</p>
        <label className="fld">{t("h_state")}<select value="Maharashtra" disabled><option>{language === "Hindi" ? "महाराष्ट्र" : "Maharashtra"}</option></select></label>
        <label className="fld">{t("h_district")}
          <select value={regDistrict} onChange={e => { setRegDistrict(e.target.value); setRegHospId(""); }}>
            <option value="">{t("h_sel_district")}</option>
            {DISTRICTS.map(d => <option key={d} value={d}>{areaHi(d)} · {hospitalsIn(d).length} {t("h_registered")}</option>)}
          </select></label>
        <label className="fld">{t("h_hospital")}
          <select value={regHospId} onChange={e => setRegHospId(e.target.value)} disabled={!regDistrict}>
            <option value="">{t("h_sel_hospital")}</option>
            {hospitalsIn(regDistrict).map(h => <option key={h.id} value={h.id}>{hospName(h.name)} · {h.srid}</option>)}
          </select></label>
        <button className="primary wide" disabled={!regHospId} onClick={registerHospital}>{t("h_signin_btn")}</button>
      </>) : <>
        {/* ---- hospital profile header ---- */}
        <div className="hprofile">
          <div><div className="eyebrow">{t("h_profile_eyebrow")}</div><h3>{hospName(hospProfile.name)}</h3><p className="muted">{areaHi(hospProfile.district)} · ☎ {hospProfile.phone}</p><div className="srid">{hospProfile.srid}</div></div>
          <div className="hpstat"><span className={`stock ${invStatus() === "Stocked" ? "good" : invStatus() === "Out" ? "" : "low"}`}>● {stockWord(invStatus())}</span><small>{invTotal()} {t("vials")}</small><button className="text-button" onClick={signOutHospital}>{t("h_switch")}</button></div>
        </div>
        {(() => { const cs = caseStats(hospProfile.hospitalId); return <div className="casestat">🩸 {t("h_cases_pre")} <b>{t("h_this_week")}: {cs.wk}</b> · {t("h_this_month")}: {cs.mo}{cs.total ? ` · ${cs.total} ${t("h_total")}` : ""}</div>; })()}
        {userType !== "hospital" && <div className="htabs">
          <button className={hospTab === "requests" ? "on" : ""} onClick={() => setHospTab("requests")}>{t("h_tab_requests")}</button>
          <button className={hospTab === "inventory" ? "on" : ""} onClick={() => setHospTab("inventory")}>{t("h_tab_inventory")}</button>
        </div>}

        {hospTab === "inventory" && <div className="invwrap">
          <div className="invadd">
            <input value={invName} onChange={e => setInvName(e.target.value)} placeholder={t("h_inv_ph")} />
            <input type="number" min="0" className="qty" value={invQty} onChange={e => setInvQty(e.target.value)} />
            <button className="primary" onClick={addAntivenom}>{t("h_add")}</button>
          </div>
          {hospInv.types.length === 0 ? <p className="muted">{t("h_inv_empty")}</p> :
            <div className="invlist">{hospInv.types.map((tp, idx) => <div className="invrow" key={idx}>
              <div><b>{tp.name}</b><small>{tp.qty} {t("vials")}</small></div>
              <div className="invbtns"><button onClick={() => adjustStock(idx, -1)} disabled={tp.qty <= 0}>{t("h_exit")}</button><span>{tp.qty}</span><button onClick={() => adjustStock(idx, 1)}>{t("h_entry")}</button></div>
            </div>)}</div>}
          {hospInv.log.length > 0 && <div className="invlog"><small>{t("h_inv_log")}</small>{hospInv.log.slice(0, 8).map((l, i) => <div key={i} className="logrow"><span>{l.delta > 0 ? "＋" : "－"}{Math.abs(l.delta)} · {l.name}</span><em>{timeAgo(l.t)}</em></div>)}</div>}
        </div>}

        {hospTab === "requests" && (!hospIncident ? <p className="muted">{t("h_no_requests")}</p> : <>
        <div className="reporttime">🕐 {t("h_reported_by")} <b>{fmtTime(hospIncident.createdAt || hospIncident.events?.[0]?.t)}</b> · {timeAgo(hospIncident.createdAt || hospIncident.events?.[0]?.t)}</div>
        <div className="dhead"><h3>{townHi(hospIncident.victim.townName)}</h3><StatusBadge s={hospIncident.status} /></div>
        {hospIncident.venom && <div className={`vbanner ${hospIncident.venom.venom === "Venomous" ? "danger" : "safe"}`}>{hospIncident.venom.venom === "Venomous" ? "⚠ " : "✓ "}{hospIncident.venom.species} · {hospIncident.venom.antivenom}</div>}
        {/* phone contact comes first: the hospital can call the victim before the app data arrives,
            and on that call urge them to finish sharing photos + answers through the app */}
        {hospIncident.status !== "CONNECTED" && (() => {
          const vp = hospIncident.victim?.phone, done = !!hospIncident.patient?.symptoms;
          return <div className={`callvictim ${done ? "ok" : ""}`}>
            {vp && <a className="call" href={`tel:${vp.replace(/\s/g, "")}`}>📞 {t("h_call_victim")} · {vp} ({t("demo_number")})</a>}
            <p>{done ? t("h_case_complete") : t("h_call_urge")}</p>
          </div>; })()}
        {hospIncident.patient && <div className="patientinfo">
          <h4>📋 {t("h_info_title")}</h4>
          <div className="pline"><span>🩹 {t("h_wound_photo")}</span><b className={hospIncident.patient.woundPhotoReceived ? "yes" : "no"}>{hospIncident.patient.woundPhotoReceived ? (hospIncident.patient.venom ? `${t("h_received")} — ${hospIncident.patient.venom.label === "Venomous" ? t("venomous") : t("nonvenomous")} (${Math.round(hospIncident.patient.venom.confidence * 100)}%)` : t("h_received")) : t("h_not_received")}</b></div>
          <div className="pline"><span>🐍 {t("h_snake_photo")}</span><b className={hospIncident.patient.snakePhotoReceived ? "yes" : "no"}>{hospIncident.patient.snakePhotoReceived ? (hospIncident.patient.species ? `${t("h_received")} — ${hospIncident.patient.species.name}` : t("h_received")) : t("h_not_received")}</b></div>
          {(hospIncident.patient.woundImage || hospIncident.patient.snakeImage) && <div className="pthumbs">
            {hospIncident.patient.woundImage && <figure className="pthumbfig"><figcaption>🩹 {t("h_wound")}</figcaption><img className="pthumb" src={hospIncident.patient.woundImage} alt="wound" /></figure>}
            {hospIncident.patient.snakeImage && <figure className="pthumbfig"><figcaption>🐍 {t("h_snake")}</figcaption><img className="pthumb" src={hospIncident.patient.snakeImage} alt="snake" /></figure>}
          </div>}
          {hospIncident.patient.descriptionText && <div className="pline"><span>📝 {t("h_desc")}</span><b className="yes">{hospIncident.patient.descriptionText}</b></div>}
          {hospIncident.patient.guesses && <div className="pline"><span>🔎 {t("h_likely")}</span><b className="yes">{hospIncident.patient.guesses.slice(0, 3).join(", ")}</b></div>}
          {hospIncident.patient.bodyPart && <div className="pline"><span>📍 {t("h_bite_loc")}</span><b className="yes">{hospIncident.patient.bodyPart}</b></div>}
          {hospIncident.patient.symptoms && <div className="pblock"><small>🩺 {t("h_symptoms")}</small>{hospIncident.patient.symptoms.map((d, i) => <div key={i} className="qa"><span>{d.q}</span><b>{d.a}</b></div>)}</div>}
        </div>}
        {(() => { const inRange = hospIncident.candidates.some(c => c.hospitalId === actingHospitalId);
          if (hospProfile) return inRange
            ? <div className="respas">{t("h_responding_as")} <b>{hospName(hospProfile.name)}</b> · <span className="ridtag">{hospProfile.srid}</span></div>
            : <div className="respas warn">⚠ {t("h_out_of_range")}</div>;
          return <label className="acting">{t("h_acting")}
            <select value={actingHospitalId} onChange={e => setActingHospitalId(e.target.value)}><option value="">{t("h_sel_hospital")}</option>{hospIncident.candidates.map(c => <option key={c.hospitalId} value={c.hospitalId}>{hospName(c.name)} ({c.distanceKm} {t("km")})</option>)}</select></label>;
        })()}
        {/* priority: the hospital the victim called accepts first; the others see the case but wait
            until it declines or 2 minutes pass (docs/DISPATCH_PRIORITY_LOGIC.md) */}
        {hospIncident.status === "BROADCASTING" && (() => {
          const mine = hospIncident.candidates.find(c => c.hospitalId === actingHospitalId);
          if (!mine) return null;
          const pa = prioActive(hospIncident), ph = pa ? hospIncident.candidates.find(c => c.hospitalId === hospIncident.priorityHospitalId) : null;
          const blocked = pa && hospIncident.priorityHospitalId !== actingHospitalId;
          return <>
            {pa && <div className={`priobanner ${blocked ? "wait" : "you"}`}>{blocked
              ? t("h_prio_other").replace("{h}", hospName(ph.name)).replace("{t}", prioLeft(hospIncident))
              : t("h_prio_you").replace("{t}", prioLeft(hospIncident))}</div>}
            {!pa && prioOpened(hospIncident) && <div className="priobanner open">{t("h_prio_open")}</div>}
            {mine.response === "pending"
              ? <div className="respond-row"><button className="accept" disabled={!actingHospitalId || blocked} onClick={() => hospitalRespond("accept")}>{t("h_accept")}</button><button className="deny" disabled={!actingHospitalId} onClick={() => hospitalRespond("deny")}>{t("h_deny")}</button></div>
              : mine.response === "denied" ? <p className="muted">{t("h_you_declined")}</p> : null}
          </>; })()}
        {hospIncident.status === "ACCEPTED" && hospIncident.acceptedHospitalId === actingHospitalId && <button className="primary wide" onClick={hospitalConfirm}>{t("h_confirm_amb")}</button>}
        {hospIncident.status === "CONNECTED" && <p className="connected-note">{t("h_connected_note")}</p>}
        {/* every alerted hospital sees who else got this case, who has priority, and who responded */}
        {hospIncident.status !== "CONNECTED" && <div className="alertedlist"><small>{t("h_alerted_for_case")}</small>
          {hospIncident.candidates.map(c => { const isP = prioActive(hospIncident) && hospIncident.priorityHospitalId === c.hospitalId;
            return <div key={c.hospitalId} className={`arow ${c.hospitalId === actingHospitalId ? "me" : ""}`}>
              <span>{hospName(c.name)}{c.hospitalId === actingHospitalId ? ` (${t("h_you")})` : ""} · {c.distanceKm} {t("km")}</span>
              <span className={`pill ${c.response} ${isP ? "prio" : ""}`}>{c.response === "accepted" ? t("pill_accepted") : c.response === "denied" ? t("pill_denied") : c.response === "closed" ? t("pill_closed") : isP ? t("pill_priority") : t("pill_notified")}</span>
            </div>; })}
        </div>}
        {incidentId && <button className="topatient" onClick={() => switchUser("public")}>{t("h_back_patient")}</button>}
      </>)}
      </>}
    </section>}
    {!navHidden && <Nav />}
  </main>;
}
export default App;
