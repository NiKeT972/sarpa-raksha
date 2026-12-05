// Sarpa Raksha dispatch API: hospital directory, SOS broadcast, priority/accept/confirm state machine.
// Data lives in JSON files under data/ (no database). See docs/DISPATCH_PRIORITY_LOGIC.md.
const express = require("express");
const cors = require("cors");
const fs = require("fs");
const path = require("path");
const { loadEnv } = require("./lib/env");
const sarpaRoutes = require("./routes/sarpaRoutes");
const { ensureSarpaData } = require("./lib/sarpaStore");

loadEnv();
ensureSarpaData();

const app = express();
const PORT = Number(process.env.PORT || 5000);
const frontendBuildPath = path.join(__dirname, "..", "frontend", "build");

app.use(
  cors({
    origin: true,   // demo: reflect any origin (local dev + LAN). Tighten for production.
    credentials: true
  })
);
app.use(express.json({ limit: "20mb" }));   // patient photos arrive as downscaled data URLs
app.use("/api/sarpa", sarpaRoutes);

app.get("/api/health", (req, res) => {
  res.json({ status: "ok" });
});

// Optional single-server mode: serve the built PWA from the same port.
if (fs.existsSync(frontendBuildPath)) {
  app.use(express.static(frontendBuildPath));
  app.get("/{*any}", (req, res) => {
    res.sendFile(path.join(frontendBuildPath, "index.html"));
  });
}

app.listen(PORT, () => {
  console.log(`Sarpa Raksha server running on port ${PORT}`);
});
