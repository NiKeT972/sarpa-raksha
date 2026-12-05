# Sarpa Raksha — Live Demo Runbook (Hospital Dispatch + Models)

Everything runs locally on your laptop. The browser shows the app in **mobile (vertical) orientation**.

## 1. Start the three services
Easiest — from the project root (`Snake_bite_project`):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_demo.ps1
```
This opens three windows and the app. Or start them manually in three terminals:

| # | Service | Command | URL |
|---|---|---|---|
| 1 | Model inference (species + venom) | `python src/inference_service.py 8000` | http://127.0.0.1:8000 |
| 2 | Node backend (dispatch + hospitals) | `cd app/sarpa-raksha/backend` → `$env:PORT=5000; node server.js` | http://127.0.0.1:5000 |
| 3 | React frontend (the app) | `cd app/sarpa-raksha/frontend` → `$env:PORT=3000; npm start`, type `A` after that| http://localhost:3000 |

Wait for the frontend to say **"Compiled successfully"**, then open **http://localhost:3000**.

## 2. Show it in mobile orientation on the laptop
Press **F12** → click the **device-toolbar** icon (phone/tablet) → pick a phone (e.g. iPhone 12) → the app renders as a vertical mobile screen. Upload-photo buttons use the laptop's file picker, exactly like a phone.

## 3. The demo script (what to click)

**A. Real ML models (Identify) — wound first, then snake (per the flow doc)**
1. Bottom nav → **Identify**.
2. **1 · Bite wound** tab → choose a wound image from **`demo_images/wounds/Venomous/`** or **`.../NonVenomous/`** → tap **Analyse bite wound →**. The **EfficientNetV2-S** venom model returns Venomous / Non-venomous.
3. **2 · Snake photo** tab → choose a snake image from **`demo_images/snakes/<species>/`** → tap **Identify snake →**. The **YOLOv11** model returns species + confidence + venom type + top matches.
4. Tap **Dispatch →** to carry the result into the emergency broadcast.

> **Image pool (`demo_images/`, 135 images):** 15 per category so it doesn't look thin —
> `snakes/`: Indian_Cobra, Common_Krait, Russells_Viper, Saw_scaled_Viper (venomous) + Indian_Rat_Snake, Indian_Python, Common_Wolf_Snake (non-venomous), 15 each;
> `wounds/`: Venomous ×15, NonVenomous ×15. Filenames include the model's confidence (e.g. `..._97pct.jpg`).
> These are real validation images the model classifies correctly — the measured accuracy is 0.836 (species) / 0.897 (venom), so if a panelist wants a blind test, pick any file from `data/species_classification/val/` and it will be right ~84% of the time.

**B. Uber-style hospital dispatch**
5. You're on **Finding you a hospital** — it broadcasts to every eligible hospital within the radius (antivenom in stock **and** ambulance ready), shows the venom banner, the satellite/Emergency-SOS labels, and (if off-road was ticked) the **forest-ranger** alert. Each hospital shows **● notified**.
6. Tap **Hospital view** (top-right) to become a hospital. Pick a hospital in **Acting as hospital**, then **Accept request** → **Confirm ambulance available →**.
7. Tap **Victim view** (top-right) to return — the victim now sees **✓ Connected**, the hospital name, distance, a **Call** button, and *"Ambulance en route — keep the patient still and wait."*

**C. Hospital detection page (no broadcast needed)**
- Bottom nav → **Locate** shows all hospitals within the radius, **N ready**, each with distance, ambulance status, phone and antivenom stock. Move the **radius slider** to show the list filter live.

## 3b. Language, body part, and images (new)
- **7 languages** via the header dropdown: **English, Hindi** + 5 state languages from the hospital data — **Marathi, Bengali, Telugu, Tamil, Kannada**. The whole victim-facing flow (home, identify, timer, snake-description questionnaire, symptom questions, body-part, result, dispatch, locate) translates live. Questionnaire answers are stored in **English** so the hospital always reads a canonical record.
- **Body-part step** (last symptom step): type it or tap 🎙 to say it in English; quick chips for common parts.
- **Photos to the hospital**: the actual wound/snake photos are downscaled and sent — they appear as thumbnails in the Hospital view alongside "Received / Not received".
- **No-photo path**: I was bitten → wound → Snake tab → 30s timer (or "Snake ran away") → **6-question snake description** → symptoms → body part → dispatch.
- Note: Indian-language strings are best-effort — have a native speaker verify medical phrasing before real use. First-aid step text and the hospital console are still English.

## 3c. SOS-first calling and hospital priority (October update)
Full rules: **[DISPATCH_PRIORITY_LOGIC.md](DISPATCH_PRIORITY_LOGIC.md)**.
- **SOS → hospitals first.** Right after SOS the chat shows the nearest eligible hospitals and the forest ranger, each with a **Call** button, *before* any photo or question. Everything the victim adds afterwards still goes to all of those hospitals.
- **The hospital the victim calls gets priority (⭐).** Only the *first* hospital called is locked in. Every alerted hospital still sees the full live case, but only the ⭐ hospital can **Accept**.
- **If it declines, or doesn't respond within 2 minutes,** the case opens to all alerted hospitals and any of them can accept from its own hospital screen. After that, acceptance and ambulance confirmation work exactly as before.
- **Hospital screen:** a **📞 Call the victim** button (victim's number shared at SOS; demo placeholder +91 00000 00000), a reminder to tell the victim to keep the app open and finish sharing, and a **"Hospitals alerted for this case"** list showing who has priority and who has responded.
- **No snake description → no snake guess.** Only snakes matching something the victim described are shown.

**Demo it:** SOS → tap **Call** on *Rural Hospital Ghoti* (it shows ⭐) → **Hospital** → *Switch* → open *Rural Hospital Nampur*: Accept is greyed out with a countdown → *Switch* → open *Ghoti* → **Deny** → *Switch* → *Nampur*: "now open", **Accept** → **Confirm ambulance** → back to the patient: Connected card at the end of the chat.

## 4. What is real vs simulated (say this to the teacher)
- **Real:** the two trained models (species YOLOv11 0.836, venom EfficientNetV2-S 0.897) running on your uploaded photo; the radius + antivenom + ambulance filtering; the full Accept → Deny → Confirm → Connected state machine over the real Node backend.
- **Simulated (clearly labeled in the UI):** hospital coordinates/stock/ambulance (dummy Nashik data — Google live-locate is next week), the *satellite relay*, and the *device Emergency SOS* — a web app can't open those; the labels mark them as placeholders for the production native build.

## 5. Next steps (post-demo)
1. **Google Maps API** → replace the static Nashik directory with live geolocation + real hospital coords (next week).
2. **On-device offline inference** → export the models to ONNX/TFLite so identification runs without the Python service.
3. **Real hospital network + ambulance API** integration; real **Android/iOS Emergency SOS** + satellite **store-and-forward** in the native build.
4. Load the other 6 states' hospital data (already in `data/hospital_directory/`) and add real ASV-stock feeds.

## Files added/changed this session
- `src/inference_service.py` — model microservice (species + venom)
- `src/build_demo_hospitals.py` — builds `app/.../backend/data/sarpa-hospitals.json` (Nashik demo)
- `app/sarpa-raksha/backend/lib/sarpaStore.js` + `routes/sarpaRoutes.js` — dispatch state machine
- `app/sarpa-raksha/backend/server.js` — CORS opened for localhost
- `app/sarpa-raksha/frontend/src/App.js` + `index.css` — Identify wiring, dispatch screens, hospital console, hospital-detection list
