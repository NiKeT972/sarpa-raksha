# -*- coding: utf-8 -*-
"""Assemble MODEL_COMPARISON.md from the venom + species comparison runs.
Reads models/venom_compare/metrics.json and models/species_compare/metrics.json."""
import os, json, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VEN = os.path.join(ROOT, "models", "venom_compare")
SPE = os.path.join(ROOT, "models", "species_compare")
OUT = os.path.join(ROOT, "docs", "MODEL_COMPARISON.md")

def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

def main():
    v = load(os.path.join(VEN, "metrics.json"))
    s = load(os.path.join(SPE, "metrics.json"))
    L = ["# SnakeGuard AI — Comparative Model Analysis",
         "",
         "Comparative study of deep and lightweight models for the two image tasks, with "
         "Grad-CAM explainability and an offline-deployment verdict. All models evaluated on a "
         "held-out test/val set they never trained on.",
         ""]

    # ---- venom ----
    if v:
        m = v["models"]
        L += ["## 1. Venomous vs Non-venomous (bite marks)",
              "",
              f"**Test set:** {v['test_size']} images "
              f"(labels: student + medical practitioner, plus the pre-labeled detection set).",
              "",
              "| Model | Type | Accuracy | Macro-F1 | Venomous recall | NonVen recall | Venomous prec | NonVen prec |",
              "|---|---|---|---|---|---|---|---|"]
        typ = {"YOLOv11n-cls": "deep (mobile)", "EfficientNetV2-S": "deep (transfer)",
               "LBP+SVM": "classical (offline)"}
        # order: best macro-F1 first
        for n in sorted(m, key=lambda k: -m[k]["macro"]["f1"]):
            d = m[n]; pc = d["per_class"]
            L.append(f"| {n} | {typ.get(n,'')} | {d['accuracy']:.3f} | {d['macro']['f1']:.3f} | "
                     f"{pc['Venomous']['recall']:.3f} | {pc['NonVenomous']['recall']:.3f} | "
                     f"{pc['Venomous']['precision']:.3f} | {pc['NonVenomous']['precision']:.3f} |")
        best = max(m, key=lambda k: m[k]["macro"]["f1"])
        L += ["",
              f"**Winner: {best}** (highest macro-F1 = {m[best]['macro']['f1']:.3f}). ",
              "Confusion matrices: `models/venom_compare/cm_*.png`. "
              "Grad-CAM overlays (orig | EfficientNet | YOLO): `models/venom_compare/gradcam/`.",
              "",
              "**Key findings (honest):**",
              "- The **classical LBP+SVM collapses to the majority class** (NonVenomous recall ~0): "
              "hand-crafted texture features carry almost no venom signal on these cluttered, "
              "augmented wound photos. A lightweight offline model is **not** viable for venom from "
              "the wound alone on this data.",
              "- **EfficientNetV2-S generalises best**; YOLOv11-cls is close but weaker on the "
              "minority (NonVenomous) class.",
              "- **Grad-CAM caveat:** heatmaps show the models do **not** always focus on the fang "
              "punctures — YOLO in particular keys on image watermarks / edges. The datasets contain "
              "stock-photo watermarks that can leak. Treat venom-from-wound as a **support signal**, "
              "not a sole decision; keep species-ID + questionnaire + fail-safe fusion in charge.",
              "- Test set is small (imbalanced ~3:1); numbers have wide confidence intervals. More "
              "expert-labeled Non-venomous bites are the priority next data step.",
              ""]

    # ---- species ----
    if s:
        L += ["## 2. Snake species identification (15 classes)",
              "",
              f"**EfficientNetV2-S** (frozen backbone + class-weighted head) vs **YOLOv11-cls "
              f"(species_v2)** on the same validation set.",
              "",
              "| Model | Val accuracy | Macro-F1 |",
              "|---|---|---|",
              f"| EfficientNetV2-S | {s['val_acc']:.3f} | {s['macro']['f1']:.3f} |"]
        if s.get("yolo_species_v2_val_acc"):
            L.append(f"| YOLOv11-cls (species_v2) | {s['yolo_species_v2_val_acc']:.3f} | (see models/metrics) |")
        # big-four recall
        big4 = ["Indian_Cobra", "Common_Krait", "Russells_Viper", "Saw_scaled_Viper"]
        pcs = s.get("per_class", {})
        rows = [f"| {k} | {pcs[k]['recall']:.3f} | {pcs[k]['f1']:.3f} |"
                for k in pcs if any(b.lower() in k.lower().replace(" ", "_") for b in big4)]
        if rows:
            L += ["", "**Big-Four recall (EfficientNetV2-S):**", "",
                  "| Species | Recall | F1 |", "|---|---|---|"] + rows
        L += ["", "Confusion matrix: `models/species_compare/cm_effnet_species.png`. "
              "Grad-CAM: `models/species_compare/gradcam/` (via gradcam_species.py).", ""]

    # ---- deployment ----
    L += ["## 3. Offline-deployment verdict",
          "",
          "| Model | Params | On-device offline? | Role |",
          "|---|---|---|---|",
          "| YOLOv11n-cls | ~1.5 M | ✅ yes (quantise to ~1–3 MB) | primary on-device classifier |",
          "| EfficientNetV2-S | ~21 M | ⚠️ heavier; quantise/distil for mobile, or online tier | highest-accuracy tier |",
          "| LBP+SVM | tiny | ✅ trivially offline | rejected for venom (no signal); may still help as a cheap wound/no-wound gate |",
          "",
          "**Plan:** ship a quantised deep classifier on-device for offline image processing; keep "
          "EfficientNetV2-S in the online tier for best accuracy; the nearby-hospital finder "
          "(30–50 km radius) is a later, separate module.",
          ""]
    open(OUT, "w", encoding="utf-8").write("\n".join(L))
    print("wrote", OUT)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
