const router = require("express").Router();
const {
  listHospitals, createStockReport,
  createIncident, findIncident, respondIncident, confirmAmbulance, cancelIncident,
  updateIncidentPatient, activeIncidents, callHospital
} = require("../lib/sarpaStore");

const languages = [
  { code: "en-IN", name: "English" }, { code: "hi-IN", name: "हिन्दी" }, { code: "mr-IN", name: "मराठी" }, { code: "pa-IN", name: "ਪੰਜਾਬੀ" }, { code: "ta-IN", name: "தமிழ்" },
  { code: "te-IN", name: "తెలుగు" }, { code: "bn-IN", name: "বাংলা" }, { code: "gu-IN", name: "ગુજરાતી" }, { code: "kn-IN", name: "ಕನ್ನಡ" }, { code: "ml-IN", name: "മലയാളം" }
];

router.get("/languages", (req, res) => res.json({ languages }));
router.get("/hospitals", (req, res) => res.json({ hospitals: listHospitals(req.query.latitude, req.query.longitude), source: "local-demo-cache" }));

router.post("/stock-reports", (req, res) => {
  const { hospitalId, status, reporterName } = req.body || {};
  if (!hospitalId || !["Stocked", "Low", "Out"].includes(status)) return res.status(400).json({ message: "hospitalId and a valid stock status are required." });
  return res.status(201).json({ message: "Thank you. The report is awaiting verification.", report: createStockReport({ hospitalId, status, reporterName }) });
});

/* ---- Dispatch (Uber-style antivenom broadcast) ---- */
router.post("/dispatch", (req, res) => {
  const { latitude, longitude, townName, phone, radiusKm, offRoad, venom, patient } = req.body || {};
  if (!Number.isFinite(Number(latitude)) || !Number.isFinite(Number(longitude)))
    return res.status(400).json({ message: "latitude and longitude are required." });
  const incident = createIncident({ latitude, longitude, townName, phone, radiusKm, offRoad, venom, patient });
  return res.status(201).json({ incident });
});

router.get("/dispatch/active", (req, res) => res.json({ incidents: activeIncidents() }));

router.get("/dispatch/:id", (req, res) => {
  const inc = findIncident(req.params.id);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  return res.json({ incident: inc });
});

router.post("/dispatch/:id/respond", (req, res) => {
  const { hospitalId, action } = req.body || {};
  if (!hospitalId || !["accept", "deny"].includes(action))
    return res.status(400).json({ message: "hospitalId and action (accept|deny) required." });
  const inc = respondIncident(req.params.id, hospitalId, action);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  if (inc.blocked) { const { blocked, ...incident } = inc; return res.status(409).json({ message: blocked, incident }); }
  return res.json({ incident: inc });
});

// victim tapped "Call" on an alerted hospital -> that hospital gets priority (docs/DISPATCH_PRIORITY_LOGIC.md)
router.post("/dispatch/:id/call", (req, res) => {
  const { hospitalId } = req.body || {};
  if (!hospitalId) return res.status(400).json({ message: "hospitalId required." });
  const inc = callHospital(req.params.id, hospitalId);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  return res.json({ incident: inc });
});

router.post("/dispatch/:id/confirm-ambulance", (req, res) => {
  const { hospitalId } = req.body || {};
  const inc = confirmAmbulance(req.params.id, hospitalId);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  return res.json({ incident: inc });
});

router.post("/dispatch/:id/patient", (req, res) => {
  const inc = updateIncidentPatient(req.params.id, (req.body || {}).patient);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  return res.json({ incident: inc });
});

router.post("/dispatch/:id/cancel", (req, res) => {
  const inc = cancelIncident(req.params.id);
  if (!inc) return res.status(404).json({ message: "Incident not found." });
  return res.json({ incident: inc });
});

module.exports = router;
