const fs = require("fs");
const path = require("path");

const dataDirectory = path.join(__dirname, "..", "data");
const hospitalsFile = path.join(dataDirectory, "sarpa-hospitals.json");
const reportsFile = path.join(dataDirectory, "sarpa-stock-reports.json");
const incidentsFile = path.join(dataDirectory, "sarpa-incidents.json");

const defaultHospitals = [
  { id: "district-hospital", name: "District Government Hospital", area: "Civil Lines", latitude: 19.9975, longitude: 73.7898, antivenomStock: "Stocked", ambulanceReady: true, phone: "+91 00000 00000", lastConfirmed: "Demo data" }
];

function ensureSarpaData() {
  fs.mkdirSync(dataDirectory, { recursive: true });
  if (!fs.existsSync(hospitalsFile)) fs.writeFileSync(hospitalsFile, JSON.stringify(defaultHospitals, null, 2));
  if (!fs.existsSync(reportsFile)) fs.writeFileSync(reportsFile, "[]");
  if (!fs.existsSync(incidentsFile)) fs.writeFileSync(incidentsFile, "[]");
}

function readJson(filePath, fallback) {
  try { return JSON.parse(fs.readFileSync(filePath, "utf8")); } catch { return fallback; }
}
function writeJson(filePath, obj) { fs.writeFileSync(filePath, JSON.stringify(obj, null, 2)); }

function distanceKm(latA, lngA, latB, lngB) {
  const rad = v => (v * Math.PI) / 180;
  const R = 6371;
  const dLat = rad(latB - latA), dLng = rad(lngB - lngA);
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(rad(latA)) * Math.cos(rad(latB)) * Math.sin(dLng / 2) ** 2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function listHospitals(latitude, longitude) {
  const hospitals = readJson(hospitalsFile, defaultHospitals);
  const valid = Number.isFinite(Number(latitude)) && Number.isFinite(Number(longitude));
  const out = hospitals.map(h => ({
    ...h,
    distanceKm: valid ? Number(distanceKm(Number(latitude), Number(longitude), h.latitude, h.longitude).toFixed(1)) : null
  }));
  return valid ? out.sort((a, b) => a.distanceKm - b.distanceKm) : out;
}

function createStockReport({ hospitalId, status, reporterName }) {
  const reports = readJson(reportsFile, []);
  const report = { id: `stock-${Date.now()}`, hospitalId, status, reporterName: reporterName || "Anonymous", createdAt: new Date().toISOString(), verificationStatus: "Pending" };
  reports.unshift(report);
  writeJson(reportsFile, reports);
  return report;
}

/* ---------------- Dispatch state machine (Uber-style antivenom broadcast) ---------------- */
// status: BROADCASTING -> ACCEPTED -> AMBULANCE_CONFIRMED -> CONNECTED  (or CANCELLED)

function getIncidents() { return readJson(incidentsFile, []); }
function saveIncidents(list) { writeJson(incidentsFile, list); }
function findIncident(id) { return getIncidents().find(i => i.id === id); }

function createIncident({ latitude, longitude, townName, phone, radiusKm, offRoad, venom, patient }) {
  const lat = Number(latitude), lng = Number(longitude);
  const radius = Number(radiusKm) || 50;
  const hospitals = readJson(hospitalsFile, defaultHospitals);
  // eligibility: antivenom in stock (not Out) AND ambulance ready.
  // Adaptive radius: start small, widen only if fewer than MIN are found, then cap at MAX nearest.
  const TIERS = [15, 25, 40, 60].filter(r => r <= radius).concat(radius);
  const MIN = 5, MAX = 9;
  const eligible = hospitals
    .map(h => ({ ...h, distanceKm: Number(distanceKm(lat, lng, h.latitude, h.longitude).toFixed(1)) }))
    .filter(h => h.antivenomStock !== "Out" && h.ambulanceReady)
    .sort((a, b) => a.distanceKm - b.distanceKm);
  let effRadius = TIERS[0], within = eligible.filter(h => h.distanceKm <= TIERS[0]);
  for (const r of TIERS) { const w = eligible.filter(h => h.distanceKm <= r); effRadius = r; within = w; if (w.length >= MIN) break; }
  const candidates = within.slice(0, MAX).map(h => ({
    hospitalId: h.id, name: h.name, area: h.area, distanceKm: h.distanceKm,
    antivenomStock: h.antivenomStock, phone: h.phone, response: "pending"
  }));

  const now = new Date().toISOString();
  const incident = {
    id: `inc-${Date.now()}`,
    createdAt: now,
    // the victim's phone is shared with the hospitals at the moment of the SOS so they can call back
    victim: { latitude: lat, longitude: lng, townName: townName || "Unknown location", phone: phone || null },
    radiusKm: effRadius,
    offRoad: !!offRoad,
    venom: venom || null,
    patient: patient || null,
    status: "BROADCASTING",
    candidates,
    acceptedHospitalId: null,
    ambulanceConfirmed: false,
    ranger: offRoad ? { notified: true, status: "Forest ranger unit alerted for off-road rescue" } : { notified: false },
    events: [
      { t: now, text: `Emergency broadcast to ${candidates.length} eligible hospital(s) within ${effRadius} km` }
    ]
  };
  if (offRoad) incident.events.push({ t: now, text: "Off-road location — forest rangers notified to reach the victim" });

  const list = getIncidents();
  list.unshift(incident);
  saveIncidents(list);
  return incident;
}

/* ---- Priority ("lock") for the hospital the victim calls — see docs/DISPATCH_PRIORITY_LOGIC.md ----
   The first hospital the victim calls gets the first right to accept. Every alerted hospital still sees
   the case; the others may accept only once the priority hospital declines or 2 minutes pass. */
const PRIORITY_WINDOW_MS = 2 * 60 * 1000;
function priorityActive(inc) {
  if (!inc || !inc.priorityHospitalId || inc.status !== "BROADCASTING") return false;
  const c = inc.candidates.find(x => x.hospitalId === inc.priorityHospitalId);
  if (!c || c.response !== "pending") return false;
  return Date.now() - Date.parse(inc.priorityAt) < PRIORITY_WINDOW_MS;
}

// the victim tapped "Call" on an alerted hospital
function callHospital(id, hospitalId) {
  const list = getIncidents();
  const inc = list.find(i => i.id === id);
  if (!inc) return null;
  const cand = inc.candidates.find(c => c.hospitalId === hospitalId);
  if (!cand || inc.status !== "BROADCASTING") return inc;
  const now = new Date().toISOString();
  if (priorityActive(inc)) {
    if (inc.priorityHospitalId !== hospitalId)
      inc.events.push({ t: now, text: `Victim also called ${cand.name} (priority stays with the first hospital called)` });
  } else if (cand.response === "pending") {
    inc.priorityHospitalId = hospitalId;
    inc.priorityAt = now; inc.priorityReleased = false;
    inc.events.push({ t: now, text: `Victim called ${cand.name}: it has the first right to accept for 2 minutes` });
  }
  saveIncidents(list);
  return inc;
}

function respondIncident(id, hospitalId, action) {
  const list = getIncidents();
  const inc = list.find(i => i.id === id);
  if (!inc) return null;
  const cand = inc.candidates.find(c => c.hospitalId === hospitalId);
  if (!cand) return inc;
  const now = new Date().toISOString();
  if (action === "deny") {
    cand.response = "denied";
    inc.events.push({ t: now, text: `${cand.name} declined the request` });
    if (inc.priorityHospitalId === hospitalId) {
      inc.priorityHospitalId = null; inc.priorityAt = null; inc.priorityReleased = true;
      inc.events.push({ t: now, text: "Priority hospital declined: the case is open to all alerted hospitals" });
    }
  } else if (action === "accept" && inc.status === "BROADCASTING") {
    if (priorityActive(inc) && inc.priorityHospitalId !== hospitalId) {
      const p = inc.candidates.find(c => c.hospitalId === inc.priorityHospitalId);
      return { ...inc, blocked: `The victim called ${p ? p.name : "another hospital"}; it has the first right to accept.` };
    }
    cand.response = "accepted";
    inc.acceptedHospitalId = hospitalId;
    inc.status = "ACCEPTED";
    inc.candidates.forEach(c => { if (c.hospitalId !== hospitalId && c.response === "pending") c.response = "closed"; });
    inc.events.push({ t: now, text: `${cand.name} ACCEPTED — awaiting ambulance confirmation` });
  }
  saveIncidents(list);
  return inc;
}

function confirmAmbulance(id, hospitalId) {
  const list = getIncidents();
  const inc = list.find(i => i.id === id);
  if (!inc) return null;
  if (inc.acceptedHospitalId !== hospitalId) return inc;
  const now = new Date().toISOString();
  inc.ambulanceConfirmed = true;
  inc.status = "CONNECTED";
  const h = inc.candidates.find(c => c.hospitalId === hospitalId);
  inc.events.push({ t: now, text: `${h ? h.name : "Hospital"} confirmed ambulance dispatch — you are connected` });
  inc.events.push({ t: now, text: "Ambulance en route. Keep the patient still and wait for pickup." });
  saveIncidents(list);
  return inc;
}

function cancelIncident(id) {
  const list = getIncidents();
  const inc = list.find(i => i.id === id);
  if (!inc) return null;
  inc.status = "CANCELLED";
  inc.events.push({ t: new Date().toISOString(), text: "Request cancelled by user" });
  saveIncidents(list);
  return inc;
}

// merge new patient info into an incident as the victim's app gathers it (wound, snake, symptoms)
function updateIncidentPatient(id, patient) {
  const list = getIncidents();
  const inc = list.find(i => i.id === id);
  if (!inc) return null;
  inc.patient = { ...(inc.patient || {}), ...(patient || {}) };
  if (patient && patient.venom) inc.venom = patient.venom;   // refine venom banner if provided
  inc.events.push({ t: new Date().toISOString(), text: "Patient information updated" });
  saveIncidents(list);
  return inc;
}

// active incidents a hospital console should see (still broadcasting, or accepted by that hospital)
function activeIncidents() {
  return getIncidents().filter(i => i.status === "BROADCASTING" || i.status === "ACCEPTED");
}

module.exports = {
  ensureSarpaData, listHospitals, createStockReport,
  createIncident, findIncident, respondIncident, confirmAmbulance, cancelIncident,
  updateIncidentPatient, activeIncidents, callHospital, priorityActive, PRIORITY_WINDOW_MS
};
