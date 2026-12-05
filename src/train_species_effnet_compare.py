# -*- coding: utf-8 -*-
"""
Species comparison: EfficientNetV2-S (frozen backbone + class-weighted linear head) on
data/species_classification (15 Indian species), evaluated on the SAME val set used by the
YOLOv11-cls species_v2 model, so the two can be compared directly. Emits per-species
precision/recall/F1, a 15x15 confusion matrix PNG, and a comparison line vs YOLO.
Grad-CAM overlays via gradcam_species.py.
"""
import os, sys, json, numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             accuracy_score, classification_report)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "species_classification")
OUT = os.path.join(ROOT, "models", "species_compare"); os.makedirs(OUT, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
PRE = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def load_split(split, classes=None):
    base = os.path.join(DATA, split)
    if classes is None:
        classes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    X, y = [], []
    for ci, c in enumerate(classes):
        d = os.path.join(base, c)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXT):
                X.append(os.path.join(d, f)); y.append(ci)
    return X, np.array(y), classes

def main():
    dev = "cpu"
    Xtr, ytr, classes = load_split("train")
    Xva, yva, _ = load_split("val", classes)
    nC = len(classes)
    print(f"classes={nC}  train={len(ytr)}  val={len(yva)}")

    net = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    fd = net.classifier[1].in_features; net.classifier = nn.Identity(); net.eval()
    for p in net.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def emb(paths):
        out = []
        for i, p in enumerate(paths):
            out.append(net(PRE(Image.open(p).convert("RGB")).unsqueeze(0)).numpy()[0])
            if (i+1) % 300 == 0: print(f"    embedded {i+1}/{len(paths)}", flush=True)
        return np.array(out, dtype=np.float32)

    print("embedding train..."); Etr = emb(Xtr)
    print("embedding val...");   Eva = emb(Xva)

    head = nn.Linear(fd, nC)
    counts = np.bincount(ytr, minlength=nC)
    w = torch.tensor(counts.sum()/(nC*np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss(weight=w)
    Xt = torch.tensor(Etr); yt = torch.tensor(ytr)
    for ep in range(300):
        opt.zero_grad(); crit(head(Xt), yt).backward(); opt.step()
    with torch.no_grad():
        y_pred = head(torch.tensor(Eva)).argmax(1).numpy()

    acc = accuracy_score(yva, y_pred)
    pm, rm, fm, _ = precision_recall_fscore_support(yva, y_pred, average="macro", zero_division=0)
    p, r, f1, sup = precision_recall_fscore_support(yva, y_pred, labels=range(nC), zero_division=0)
    print(f"\n[EfficientNetV2-S species] val_acc={acc:.3f}  macroF1={fm:.3f}")
    print(classification_report(yva, y_pred, target_names=classes, zero_division=0))

    cm = confusion_matrix(yva, y_pred, labels=range(nC))
    fig, ax = plt.subplots(figsize=(8, 7)); im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(nC)); ax.set_yticks(range(nC))
    ax.set_xticklabels(classes, rotation=90, fontsize=7); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"EfficientNetV2-S species  acc={acc:.3f}")
    for i in range(nC):
        for j in range(nC):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cm_effnet_species.png"), dpi=130); plt.close(fig)

    torch.save({"classes": classes, "head": head.state_dict()}, os.path.join(OUT, "effnet_species_head.pt"))
    res = dict(model="EfficientNetV2-S", val_acc=round(float(acc), 4),
               macro=dict(precision=round(float(pm), 4), recall=round(float(rm), 4), f1=round(float(fm), 4)),
               per_class={classes[i]: dict(precision=round(float(p[i]), 4), recall=round(float(r[i]), 4),
                                           f1=round(float(f1[i]), 4), support=int(sup[i])) for i in range(nC)})
    # compare vs YOLO species_v2 if metrics available
    yolo_acc = None
    mj = os.path.join(ROOT, "models", "metrics", "metrics.json")
    if os.path.exists(mj):
        try:
            d = json.load(open(mj))
            yolo_acc = d.get("species", {}).get("accuracy") or d.get("snake_id", {}).get("accuracy")
        except Exception:
            pass
    res["yolo_species_v2_val_acc"] = yolo_acc
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print(f"\nEfficientNetV2-S val_acc={acc:.3f}  |  YOLOv11 species_v2 val_acc={yolo_acc}")
    print(f"-> {OUT}")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
