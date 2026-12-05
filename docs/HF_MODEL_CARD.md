---
license: agpl-3.0
library_name: onnx
pipeline_tag: image-classification
tags:
  - onnx
  - onnxruntime-web
  - image-classification
  - snakebite
  - snake-species
  - yolo
  - efficientnet
  - healthcare
  - india
---

# Sarpa Raksha: on-device snake and bite-wound models (ONNX)

ONNX models used by **Sarpa Raksha**, a snakebite-emergency web app (PWA) for India. The app downloads these
files once, caches them in the browser, and runs them on the phone with `onnxruntime-web`. No server is needed and
no image leaves the device.

> **Not a medical device.** These are research models from a student capstone project. They must never be the
> basis for a clinical decision. In a snakebite emergency in India, call **108** and go to the nearest hospital.

## Files

| File | Model | Task | Input | Output |
|---|---|---|---|---|
| `species.onnx` | YOLO11n-cls (Ultralytics), ~6 MB | Snake species, 15 classes | `images` float32 `[1, 3, 224, 224]` | `output0` softmax `[1, 15]` |
| `venom.onnx` | EfficientNetV2-S backbone + linear head, ~81 MB | Bite wound: venomous vs non-venomous | `image` float32 `[N, 3, 224, 224]` | `prob` softmax `[N, 2]` = `[NonVenomous, Venomous]` |
| `species_classes.json` | - | Class names for `species.onnx`, in output order | - | - |
| `species_effnetv2s.onnx` | EfficientNetV2-S (timm), ~81 MB | Snake species, 15 classes (Colab retrain) | `image` float32 `[N, 3, 224, 224]` | `prob` softmax `[N, 15]` |

`species_effnetv2s.onnx` is kept for reference only. The paper reports 90.4% top-1 for this retrain, but its evaluation
outputs are not available, so the app uses `species.onnx`, whose results below are reproducible.

## Preprocessing

Both deployed models take RGB, channels-first (NCHW) float32 tensors.

| Model | Steps |
|---|---|
| `species.onnx` | Resize the **shorter side to 224**, centre-crop 224×224, scale to [0, 1] (`/255`). **No** mean/std normalization (Ultralytics classify preprocessing). |
| `venom.onnx` | Resize the **shorter side to 232**, centre-crop 224×224, scale to [0, 1], then ImageNet normalization: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` (torchvision preprocessing). |
| `species_effnetv2s.onnx` | Resize the shorter side to 256, centre-crop 224×224, `/255`. Normalization is baked into the graph. |

Do not stretch a non-square photo to 224×224: keep the aspect ratio, then crop.

## Classes (`species.onnx`)

Index order as in `species_classes.json`. The "Big Four" species responsible for most snakebite deaths in India
are in **bold**.

`Black_Headed_Royal_Snake`, **`Common_Krait`**, `Common_Trinket`, `Common_Wolf_Snake`, `Indian_Cat_Snake`,
**`Indian_Cobra`**, `Indian_Python`, `Indian_Rat_Snake`, `Indian_Sand_Boa`, `Keelback`, `Kukri_Snake`, `Pit_Viper`,
`Racer_Snake`, **`Russells_Viper`**, **`Saw_Scaled_Viper`**

## Results

### Species identification (`species.onnx`, YOLO11n-cls)

Validation set: 590 images, 15 classes. **Accuracy 0.836, macro-F1 0.807** (macro precision 0.815, macro recall 0.809).
For comparison, an EfficientNetV2-S with a frozen backbone reached 0.761 accuracy / 0.731 macro-F1 on the same split.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Black Headed Royal Snake | 0.923 | 0.571 | 0.706 | 21 |
| **Common Krait** | 0.800 | 0.727 | 0.762 | 22 |
| Common Trinket | 0.722 | 0.684 | 0.703 | 19 |
| Common Wolf Snake | 0.750 | 0.818 | 0.783 | 22 |
| Indian Cat Snake | 0.833 | 0.800 | 0.816 | 25 |
| **Indian Cobra** | 0.815 | 0.880 | 0.846 | 25 |
| Indian Python | 0.921 | 0.906 | 0.913 | 64 |
| Indian Rat Snake | 0.835 | 0.874 | 0.854 | 87 |
| Indian Sand Boa | 0.690 | 0.833 | 0.755 | 24 |
| Keelback | 0.789 | 0.789 | 0.789 | 19 |
| Kukri Snake | 0.773 | 0.773 | 0.773 | 22 |
| Pit Viper | 0.778 | 0.903 | 0.836 | 31 |
| Racer Snake | 0.935 | 0.809 | 0.867 | 89 |
| **Russells Viper** | 0.900 | 0.887 | 0.894 | 71 |
| **Saw Scaled Viper** | 0.754 | 0.878 | 0.811 | 49 |

### Venomous vs non-venomous from a bite photo (`venom.onnx`, EfficientNetV2-S)

Held-out test set: **58 images** (43 venomous, 15 non-venomous). **Accuracy 0.897, macro-F1 0.865.**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Venomous | 0.930 | 0.930 | 0.930 | 43 |
| NonVenomous | 0.800 | 0.800 | 0.800 | 15 |

Compared on the same test set: YOLO11n-cls 0.845 / 0.783, LBP + SVM 0.741 / 0.426 (collapses to the majority class).

## Limitations

- **Small, imbalanced venom test set** (58 images, about 3:1). The confidence intervals are wide.
- **Shortcut learning.** Grad-CAM shows the venom models sometimes attend to stock-photo watermarks and image
  edges instead of the fang marks. Treat the venom output as a weak support signal, never as a decision.
- **Dataset bias.** The images are mostly web and stock photos, not phone photos taken in the field. Expect lower
  accuracy on real-world photos (night, blur, partial views, juveniles).
- **Closed set.** `species.onnx` always picks one of 15 classes, even for a snake (or object) outside them.
- **Known confusions:** Indian Rat Snake ↔ Racer Snake, and Common Trinket ↔ Indian Cobra / Rat Snake.
  Black Headed Royal Snake has low recall (0.571).
- Labels come from public datasets and student labelling, partly reviewed by a medical practitioner. They have
  not been independently verified by herpetologists or clinicians.

## Intended use

Research and education: a demonstration of offline, on-device image models inside an emergency-response app.
**Out of scope:** diagnosis, treatment or antivenom decisions, or any use that delays transport to hospital.

## How to use (Python)

```python
import json, numpy as np, onnxruntime as ort
from PIL import Image
from huggingface_hub import hf_hub_download

repo = "niketKorgaonkar/sarpa-raksha-models"
sess = ort.InferenceSession(hf_hub_download(repo, "species.onnx"))
classes = json.load(open(hf_hub_download(repo, "species_classes.json")))

img = Image.open("snake.jpg").convert("RGB")
s = 224 / min(img.size)
img = img.resize((max(224, round(img.width * s)), max(224, round(img.height * s))))
l, t = (img.width - 224) // 2, (img.height - 224) // 2
x = np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255
probs = sess.run(None, {"images": x.transpose(2, 0, 1)[None]})[0][0]
print(classes[int(probs.argmax())], float(probs.max()))
```

## Project

Sarpa Raksha, Group 65: Annesha Roy, Shrankhla Jawla, Niket Korgaonkar, Mahi Gupta. Guide: Prof. Poorva Agrawal,
Department of CSBS, MPSTME, SVKM's NMIMS. Paper: *Sarpa Raksha: An Offline On-Device Snakebite Triage and Hospital
Referral for Low-Connectivity Regions*, ICCTRDA 2026 (Springer LNNS).
Code: https://github.com/NiKeT972/sarpa-raksha · Live app: https://sarpa-raksha.vercel.app

## License

`species.onnx` is derived from Ultralytics YOLO11, which is licensed under **AGPL-3.0**, so this repository uses
AGPL-3.0.
