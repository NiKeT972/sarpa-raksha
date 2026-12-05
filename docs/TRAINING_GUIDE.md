# SnakeGuard — GPU Retraining Kit (species, 15 classes)

> **Status:** this notebook trains an EfficientNetV2-S species model. Its export is published as
> `species_effnetv2s.onnx` on [Hugging Face](https://huggingface.co/niketKorgaonkar/sarpa-raksha-models). The paper
> reports 90.4% top-1 for it, but that run's evaluation outputs aren't available, so the app does **not** use it. The deployed species model is **YOLO11n-cls**
> (`species.onnx`, 83.6% accuracy / 0.807 macro-F1; trained with `src/train_species_v2.py`).
> To deploy a retrained model, upload it to the HF repo and update the preprocessing in
> `app/sarpa-raksha/frontend/src/onnxInfer.js` to match (this notebook's export: resize 256, crop 224, `/255`,
> normalization baked in).

Goal: push **every** class into 85–95% with a balanced, publishable pipeline.

## Files
- `notebooks/SnakeGuard_Train.ipynb` — the training notebook (Colab/Kaggle GPU).
- `species_classification.zip` — the dataset (train 2,337 + val 590, no cache files).

## Run on Google Colab (free T4)
1. Open https://colab.research.google.com → **File → Upload notebook** → pick `notebooks/SnakeGuard_Train.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Run cells top to bottom. At the "Get the dataset" cell it asks you to upload — choose `species_classification.zip`.
   - The zip is ~142 MB; if the in-notebook upload is slow, instead put the zip in **Google Drive**, mount it
     (`from google.colab import drive; drive.mount('/content/drive')`) and unzip from there — faster and resumable.
4. Training runs ~40 epochs with early stopping (a few minutes on a T4).
5. The last cell downloads **species.onnx**, **species_classes.json**, **confusion_matrix.png**.

## Run on Kaggle (free GPU)
1. **Create → New Notebook → File → Upload** `notebooks/SnakeGuard_Train.ipynb`.
2. **Settings → Accelerator → GPU T4 x2**; **Add Data →** upload `species_classification.zip` as a Dataset.
3. Set `DATA_ROOT = '/kaggle/input/<your-dataset-name>/species_classification'` in the Config cell. Run all.
4. Find outputs under `/content/out` (or `/kaggle/working/out`).

## What the notebook does (and reports honestly)
- **Leakage check** — flags any image duplicated across train/val (must be 0 to trust the numbers).
- **Balanced training** — inverse-frequency sampler + class-weighted loss so the small classes aren't drowned.
- **Backbone** — ImageNet-pretrained `tf_efficientnetv2_s` (swap `MODEL_NAME` to `convnext_tiny` to compare/ensemble).
- **Augmentation** matched to the app's on-device resize/crop (RandomResizedCrop 224 train; Resize 256 + CenterCrop 224 val).
- **Metrics** — overall acc, **macro-F1**, **per-class precision/recall**, confusion matrix, and a per-class "vs 85% target" list.
- **ONNX export** with **normalization baked in** — the phone app just feeds a `/255` image (resize 256 → crop 224).

## Send back to me
`species.onnx` + `species_classes.json` + the printed per-class report. I'll:
- wire the new model into the app (`public/models/`) and update `onnxInfer.js` (resize 256 → crop 224, no extra norm — it's inside the ONNX),
- and tell you which classes, if any, still need more images.

## If a class is still < 85% (add images — target ~250–300/class)
Most likely: **Black-headed Royal Snake, Common Trinket, Indian Cat Snake, Common Krait, Common Wolf Snake,
Indian Sand Boa** (all had <100 train images). Prefer **diverse real/phone-style photos** (varied angle, lighting,
background) — that also closes the lab→real-world gap. Citable, licensed sources: **iNaturalist (research-grade),
GBIF, Kaggle snake datasets** (keep attribution for the paper).

Note: two errors are *confusion*, not scarcity — **Rat Snake↔Racer** and **Trinket↔Cobra/Rat**; the stronger
backbone + augmentation targets those, but a few hard cases may persist. We report the true numbers.
