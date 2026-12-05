# Sarpa Raksha

**A snakebite-emergency web app for India: on-device AI identifies the snake and checks the bite wound, then an SOS
reaches the nearest hospital that has antivenom and an ambulance ready.**

[**Live demo**](https://sarpa-raksha.vercel.app) · [**Models on Hugging Face**](https://huggingface.co/niketKorgaonkar/sarpa-raksha-models) · Published at **ICCTRDA 2026 (Springer LNNS)**

> ⚠️ **Research prototype, not a medical device.** Do not use it to make medical decisions.
> In a snakebite emergency in India, **call 108** and go to the nearest hospital.

| Home / SOS | Snake identification | Hospital console | Victim connected |
|---|---|---|---|
| <img src="docs/images/screen_home.png" alt="Home screen with the SOS button" width="200"> | <img src="docs/images/screen_identify.png" alt="On-device snake identification: Indian Cobra" width="200"> | <img src="docs/images/screen_hospital.png" alt="Hospital console with the live case" width="200"> | <img src="docs/images/screen_connected.png" alt="Victim screen showing Connected" width="200"> |

---

## The problem

India has the highest snakebite death toll in the world: an estimated **58,000 deaths a year** (Million Death
Study, Suraweera et al., *eLife* 2020), mostly among farm workers in rural areas. Four species, the **"Big Four"**
(Indian cobra, common krait, Russell's viper and saw-scaled viper), cause most of them. Polyvalent antivenom works
against all four, but it has to be given **quickly**, and victims lose critical time:

- they don't know whether the snake was venomous, so they wait or go to a traditional healer;
- they don't know which nearby hospital actually has antivenom in stock and an ambulance free;
- many bites happen far from roads and phone coverage.

## What the app does

1. **Identify the snake** from a photo: 15 Indian species, including the Big Four, with a YOLO11n-cls model that
   runs **on the phone**. No server is needed and the photo never leaves the device.
2. **Check the bite wound** from a photo: venomous or non-venomous, with an EfficientNetV2-S model, also on-device.
3. **No photo? Answer six questions** about the snake (colour, pattern, head shape and so on) to get likely species.
4. **Fuse the signals fail-safe:** the case is treated as venomous if *any* signal says venomous. The app never
   talks a victim out of going to hospital.
5. **SOS dispatch:** the case goes at once to the nearest hospitals that have antivenom **and** an ambulance ready,
   using an adaptive search radius. The hospital the victim calls gets the first right to accept. It **accepts**,
   **confirms the ambulance**, and the victim's screen shows **Connected** with the hospital's number.

## Architecture

```mermaid
flowchart LR
    subgraph PWA["Victim PWA (runs offline)"]
        SOS([SOS button]) --> ID{Photo?}
        ID -- snake photo --> SP["Species model<br/>YOLO11n-cls · 15 classes<br/>onnxruntime-web"]
        ID -- bite photo --> VM["Venom model<br/>EfficientNetV2-S<br/>onnxruntime-web"]
        ID -- no photo --> Q["6-question snake description<br/>+ symptoms + bite site"]
        SP --> F
        VM --> F
        Q --> F
        F["Fail-safe fusion<br/>venom = OR of all signals<br/>severity = worst case"]
    end

    HF[("Hugging Face<br/>ONNX models<br/>cached after 1st load")] -.-> SP
    HF -.-> VM

    F --> D
    subgraph DISPATCH["Dispatch"]
        D["Find eligible hospitals<br/>antivenom in stock + ambulance ready"] --> R["Adaptive radius<br/>15 → 25 → 40 → 50 km<br/>min 5, max 9 hospitals"]
        R --> B["Broadcast case to all<br/>+ forest ranger if off-road"]
        B --> P["Priority: hospital the victim calls<br/>others wait; released on decline<br/>or after 2 min"]
        P --> A["Accept"] --> C["Confirm ambulance"]
    end

    B -. live case .-> HC["Hospital console<br/>photos, symptoms, Accept / Decline"]
    HC -.-> A
    C --> OK([Victim: ✓ Connected<br/>hospital name + number])
```

- **Victim PWA:** React app installable on a phone. Both image models run in the browser with `onnxruntime-web`
  (WebAssembly). The ~87 MB of models download once from Hugging Face with a progress bar, then load from the
  browser cache. A service worker caches the app itself, so after the first visit everything works offline.
- **Dispatch API:** Node/Express with a JSON-file store, no database. It holds the case state machine
  (broadcast → priority → accept → ambulance confirmed → connected). Rules: [docs/DISPATCH_PRIORITY_LOGIC.md](docs/DISPATCH_PRIORITY_LOGIC.md).
- **Live demo mode:** on a public host the app runs **with no backend at all**. Dispatch runs on the same device:
  the Victim view and the Hospital view share the browser's storage, so one phone can play both sides.
- **ML pipeline:** Python (PyTorch, torchvision, Ultralytics, timm, scikit-learn) for dataset building, training,
  evaluation, Grad-CAM and ONNX export.

## Results

All numbers are on held-out data the models never trained on.

### Snake species identification (15 classes, 590 validation images)

| Model | Accuracy | Macro-F1 | Size | Deployed |
|---|---|---|---|---|
| **YOLO11n-cls** | **83.6%** | **0.807** | 6 MB | ✅ on-device |
| EfficientNetV2-S (frozen backbone) | 76.1% | 0.731 | 81 MB | |

Big Four recall (YOLO11n-cls): cobra 0.88, Russell's viper 0.89, saw-scaled viper 0.88, common krait 0.73.

> **Note on the paper's number.** The paper reports 90.4% top-1 for a fully fine-tuned EfficientNetV2-S
> (`species_effnetv2s.onnx` on Hugging Face). That run's evaluation outputs aren't in this repo, so the app ships
> YOLO11n-cls, whose results above are reproducible from the code here.

<img src="docs/images/species_confusion_matrix.png" alt="Species confusion matrix, YOLO11n-cls" width="620">

### Venomous vs non-venomous from a bite photo (58 test images)

| Model | Accuracy | Macro-F1 | Venomous recall | Non-venomous recall |
|---|---|---|---|---|
| **EfficientNetV2-S** | **89.7%** | **0.865** | 0.93 | 0.80 |
| YOLO11n-cls | 84.5% | 0.783 | 0.93 | 0.60 |
| LBP + SVM (classical) | 74.1% | 0.426 | 1.00 | 0.00 |

The classical LBP + SVM baseline collapses to the majority class: hand-crafted texture features carry almost no
venom signal on these photos. Full comparison: [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md).

<img src="docs/images/venom_confusion_matrix.png" alt="Venom confusion matrix, EfficientNetV2-S" width="300">

### Explainability (Grad-CAM)

| Species model looks at the snake | Venom model: a correct case | Venom model: shortcut learning |
|---|---|---|
| <img src="docs/images/gradcam_species_cobra.jpg" width="220"> | <img src="docs/images/gradcam_venom_correct.jpg" width="330"> | <img src="docs/images/gradcam_venom_leakage.jpg" width="330"> |

The right-hand case is a non-venomous bite that both venom models call venomous, while attending to the image
edges and background rather than the wound. That is why the venom model is only a **support signal**.

### Fail-safe fusion (simulation)

A Monte Carlo simulation of 20,000 synthetic cases ([`src/fusion_simulation.py`](src/fusion_simulation.py))
compares how three ways of combining the models mis-triage patients:

| Policy | Under-triage (dangerous) | Over-triage |
|---|---|---|
| Best single signal (questionnaire) | 2.71% | 4.29% |
| Soft average of signals | 4.39% | 7.83% |
| **OR / MAX (Sarpa Raksha)** | **0.03%** | 18.47% |

Sarpa Raksha deliberately trades more over-triage (sending someone to hospital who didn't strictly need antivenom)
for almost no under-triage.

<img src="docs/images/fusion_tradeoff.png" alt="Fusion policy trade-off" width="620">

## Honest limitations

- **Small, imbalanced venom test set:** 58 images (43 venomous, 15 non-venomous), so the confidence intervals are wide.
- **Shortcut learning:** Grad-CAM shows the venom models sometimes key on stock-photo **watermarks** and image edges
  instead of the fang marks. The training images are mostly web and stock photos, not phone photos from the field.
- **Simulated hospital data:** in the demo district (Nashik), the hospitals' coordinates, antivenom stock, ambulance
  status and phone numbers are simulated, and every phone number is a placeholder. The **satellite relay** and the
  device **Emergency SOS** are placeholders too, because a web app cannot use them.
- **The live demo runs dispatch on a single device:** the Victim view and the Hospital view share the browser's
  storage. Cross-device dispatch needs the Node backend (runs locally; hosted version optional).
- **Translations:** the six Indian-language translations have **not been verified by native speakers**, and the
  first-aid steps and hospital console are English only.
- The species model is a closed set: it always picks one of its 15 classes.
- The fusion numbers come from a simulation, not from real patients.

## Features

- 🚨 **One-tap SOS** that alerts hospitals first, then collects details while help is on the way.
- 📷 **Offline, on-device AI** for the snake photo and the bite photo, plus a no-photo questionnaire path.
- 🏥 **Smart dispatch:** antivenom and ambulance filtering, adaptive radius, priority for the called hospital,
  2-minute fallback, accept → confirm ambulance → connected.
- 🌲 **Forest-ranger alert** for off-road bites.
- 🌐 **7 languages:** English, Hindi, Marathi, Bengali, Telugu, Tamil and Kannada.
- 🎙 **Voice:** the assistant reads its messages aloud in the chosen language, and the bite location can be spoken (English).
- 📱 **Installable PWA:** after the first visit, the app and both models work with no network at all.
- 🗂 **Antivenom hospital directory:** 1,284 facilities in 10 states, from public sources
  ([data/hospital_directory/](data/hospital_directory/)).

## Tech stack

| Layer | Tools |
|---|---|
| Frontend | React 19 (Create React App), PWA, Web Speech API |
| On-device ML | ONNX, onnxruntime-web 1.19 (WebAssembly), Cache Storage |
| Backend | Node.js, Express 5, JSON-file store |
| ML training | Python, PyTorch, torchvision, Ultralytics YOLO11, timm, scikit-learn, Grad-CAM |
| Hosting | Vercel (app), Hugging Face Hub (models) |

## Run locally

Requirements: Node.js 18 or later.

```bash
git clone https://github.com/NiKeT972/sarpa-raksha.git
cd sarpa-raksha/app/sarpa-raksha

# 1. Dispatch API on http://localhost:5000
cd backend && npm install && npm start

# 2. In a second terminal: the app on http://localhost:3000
cd frontend && npm install && npm start
```

Open http://localhost:3000 and use your browser's device toolbar for a phone-sized view. On `localhost` the app
uses the backend; on any public host it switches to the offline single-device mode automatically.

The models load from Hugging Face by default. To use another source, set `REACT_APP_MODEL_BASE`, or put
`species.onnx`, `venom.onnx` and `species_classes.json` in `frontend/public/models/` (the app falls back there).
The full demo script is in [docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md).

## Retrain the models

```bash
pip install -r requirements.txt
```

- **Species (deployed YOLO11n-cls):** `src/train_species_v2.py`, evaluated with `src/eval_species_v2.py`.
- **Species on a free GPU (EfficientNetV2-S, Colab or Kaggle):** [notebooks/SnakeGuard_Train.ipynb](notebooks/SnakeGuard_Train.ipynb),
  see [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).
- **Venom model comparison:** `src/train_venom_compare.py`, with Grad-CAM in `src/gradcam_venom.py`.
- **Export to ONNX:** `src/export_onnx.py`.

The image datasets (about 2.4 GB) are not included; see [docs/DATASET_INVENTORY.md](docs/DATASET_INVENTORY.md) for
sources and licences. The **questionnaire random-forest models** (`src/train_tabular.py`, trained on a synthetic
questionnaire dataset from `src/generate_questionnaire_dataset.py`) and the LBP + SVM baseline exist but are
**not included** in this repository because of their size (`*.joblib`, 5–51 MB each). The app's no-photo path uses
its own rule-based matching instead.

## Repository structure

```
app/sarpa-raksha/
  frontend/          React PWA: src/App.js, src/onnxInfer.js (on-device AI), src/i18n.js (7 languages)
  backend/           Express dispatch API: lib/sarpaStore.js (radius, priority, accept), routes/
data/hospital_directory/   1,284 antivenom facilities (CSV) + sources and verification notes
docs/                Runbook, model comparison, dispatch rules, training guide, dataset inventory, model card
docs/images/         Confusion matrices, Grad-CAM, pipeline and fusion figures
models/              Metrics (JSON), confusion matrices, Grad-CAM outputs, YOLO run summaries (weights on HF)
notebooks/           Colab/Kaggle retraining notebook
src/                 Python ML pipeline: datasets, training, evaluation, Grad-CAM, fusion simulation, ONNX export
scripts/             Windows launchers for the local demo
```

## Publication

*Sarpa Raksha: An Offline On-Device Snakebite Triage and Hospital Referral for Low-Connectivity Regions.*
A. Roy, S. Jawla, N. Korgaonkar, M. Gupta, P. Agrawal. **ICCTRDA 2026** (Springer, *Lecture Notes in Networks and
Systems*), Paper ID 461.

## Team

Annesha Roy, Shrankhla Jawla, Niket Korgaonkar and Mahi Gupta.
Guide: **Prof. Poorva Agrawal**, Department of CSBS, MPSTME, SVKM's NMIMS.

### My contribution

<!-- TODO (Niket): replace these with what you personally built -->
- TODO
- TODO
- TODO

## License

License: TBD (team decision); YOLO11 components are AGPL-3.0.

## Disclaimer

Sarpa Raksha is a **student research prototype and not a medical device**. Its predictions can be wrong, and its
hospital, stock and ambulance data are simulated. **Never** use it to decide whether someone needs treatment.
For any suspected snakebite in India, **call 108** and go to the nearest hospital immediately. Keep the person
still, and do not cut, suck or tie the bite.
