# SnakeGuard AI — Comparative Model Analysis

Comparative study of deep and lightweight models for the two image tasks, with Grad-CAM explainability and an offline-deployment verdict. All models evaluated on a held-out test/val set they never trained on.

## 1. Venomous vs Non-venomous (bite marks)

**Test set:** 58 images (labels: student + medical practitioner, plus the pre-labeled detection set).

| Model | Type | Accuracy | Macro-F1 | Venomous recall | NonVen recall | Venomous prec | NonVen prec |
|---|---|---|---|---|---|---|---|
| EfficientNetV2-S | deep (transfer) | 0.897 | 0.865 | 0.930 | 0.800 | 0.930 | 0.800 |
| YOLOv11n-cls | deep (mobile) | 0.845 | 0.783 | 0.930 | 0.600 | 0.870 | 0.750 |
| LBP+SVM | classical (offline) | 0.741 | 0.426 | 1.000 | 0.000 | 0.741 | 0.000 |

**Winner: EfficientNetV2-S** (highest macro-F1 = 0.865). 
Confusion matrices: `models/venom_compare/cm_*.png`. Grad-CAM overlays (orig | EfficientNet | YOLO): `models/venom_compare/gradcam/`.

**Key findings (honest):**
- The **classical LBP+SVM collapses to the majority class** (NonVenomous recall ~0): hand-crafted texture features carry almost no venom signal on these cluttered, augmented wound photos. A lightweight offline model is **not** viable for venom from the wound alone on this data.
- **EfficientNetV2-S generalises best**; YOLOv11-cls is close but weaker on the minority (NonVenomous) class.
- **Grad-CAM caveat:** heatmaps show the models do **not** always focus on the fang punctures — YOLO in particular keys on image watermarks / edges. The datasets contain stock-photo watermarks that can leak. Treat venom-from-wound as a **support signal**, not a sole decision; keep species-ID + questionnaire + fail-safe fusion in charge.
- Test set is small (imbalanced ~3:1); numbers have wide confidence intervals. More expert-labeled Non-venomous bites are the priority next data step.

## 2. Snake species identification (15 classes)

**EfficientNetV2-S** (frozen backbone + class-weighted head) vs **YOLOv11-cls (species_v2)** on the same validation set.

| Model | Val accuracy | Macro-F1 |
|---|---|---|
| EfficientNetV2-S | 0.761 | 0.731 |
| YOLOv11-cls (species_v2) | 0.836 | (see models/metrics) |

**Big-Four recall (EfficientNetV2-S):**

| Species | Recall | F1 |
|---|---|---|
| Common_Krait | 0.773 | 0.756 |
| Indian_Cobra | 0.840 | 0.724 |
| Russells_Viper | 0.732 | 0.782 |
| Saw_Scaled_Viper | 0.837 | 0.739 |

Confusion matrix: `models/species_compare/cm_effnet_species.png`. Grad-CAM: `models/species_compare/gradcam/` (via gradcam_species.py).

## 3. Offline-deployment verdict

| Model | Params | On-device offline? | Role |
|---|---|---|---|
| YOLOv11n-cls | ~1.5 M | ✅ yes (quantise to ~1–3 MB) | primary on-device classifier |
| EfficientNetV2-S | ~21 M | ⚠️ heavier; quantise/distil for mobile, or online tier | highest-accuracy tier |
| LBP+SVM | tiny | ✅ trivially offline | rejected for venom (no signal); may still help as a cheap wound/no-wound gate |

**Plan:** ship a quantised deep classifier on-device for offline image processing; keep EfficientNetV2-S in the online tier for best accuracy; the nearby-hospital finder (30–50 km radius) is a later, separate module.
