# -*- coding: utf-8 -*-
"""
Comparative venom (Venomous vs NonVenomous) bite-mark study on data/venom_bite.
Trains and evaluates THREE models on the SAME test set:
  1. YOLOv11n-cls        (Ultralytics, deep, mobile-friendly)
  2. EfficientNetV2-S     (torchvision, ImageNet-pretrained; frozen backbone + class-weighted head)
  3. LBP + SVM            (classical, lightweight, fully offline, NumPy LBP -> RBF-SVM)
Outputs per model: accuracy, precision/recall/F1 (per class + macro), confusion matrix PNG,
all collected into models/venom_compare/metrics.json + a markdown comparison table.
Grad-CAM overlays are produced separately (gradcam_venom.py) for the two deep models.
"""
import os, sys, json, argparse, numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             accuracy_score, classification_report)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "venom_bite")
OUT = os.path.join(ROOT, "models", "venom_compare")
CLASSES = ["NonVenomous", "Venomous"]            # index 0,1
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
os.makedirs(OUT, exist_ok=True)

def load_split(split):
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        d = os.path.join(DATA, split, c)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXT):
                X.append(os.path.join(d, f)); y.append(ci)
    return X, np.array(y)

# ---------------- shared eval ----------------
def evaluate(name, y_true, y_pred, results):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # confusion matrix figure
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASSES, rotation=20, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=12)
    ax.set_title(f"{name}\nacc={acc:.3f}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"cm_{name}.png"), dpi=130); plt.close(fig)
    results[name] = dict(
        accuracy=round(float(acc), 4),
        macro=dict(precision=round(float(pm), 4), recall=round(float(rm), 4), f1=round(float(fm), 4)),
        per_class={CLASSES[i]: dict(precision=round(float(p[i]), 4), recall=round(float(r[i]), 4),
                                    f1=round(float(f1[i]), 4), support=int(sup[i])) for i in range(2)},
        confusion_matrix={"labels": CLASSES, "rows_true_cols_pred": cm.tolist()})
    print(f"\n[{name}] acc={acc:.3f}  macroF1={fm:.3f}")
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=CLASSES, zero_division=0))

# ---------------- 1. YOLOv11-cls ----------------
def run_yolo(Xte, yte, results, epochs):
    from ultralytics import YOLO
    weights = os.path.join(ROOT, "yolo11n-cls.pt")
    m = YOLO(weights)
    m.train(data=DATA, epochs=epochs, imgsz=128, batch=16, workers=0,
            project=OUT, name="yolo", exist_ok=True, verbose=False, plots=False)
    best = os.path.join(OUT, "yolo", "weights", "best.pt")
    clf = YOLO(best)
    y_pred = []
    for p in Xte:
        r = clf.predict(p, imgsz=128, verbose=False)[0]
        # map YOLO's class index (by its names) to our CLASSES order
        top = int(r.probs.top1); yolo_name = clf.names[top]
        y_pred.append(CLASSES.index(yolo_name))
    evaluate("YOLOv11n-cls", yte, np.array(y_pred), results)
    return best

# ---------------- 2. EfficientNetV2-S ----------------
def run_effnet(Xtr, ytr, Xte, yte, results):
    import torch, torch.nn as nn
    from torchvision import models, transforms
    dev = "cpu"
    net = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    fd = net.classifier[1].in_features
    net.classifier = nn.Identity(); net.eval()
    for pm in net.parameters():
        pm.requires_grad_(False)
    pre = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224),
                              transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def emb(paths):
        out = []
        for p in paths:
            x = pre(Image.open(p).convert("RGB")).unsqueeze(0)
            out.append(net(x).numpy()[0])
        return np.array(out, dtype=np.float32)

    Etr = emb(Xtr); Ete = emb(Xte)
    head = nn.Linear(fd, 2)
    counts = np.bincount(ytr, minlength=2)
    w = torch.tensor(counts.sum()/(2*np.maximum(counts, 1)), dtype=torch.float32)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=5e-3)
    crit = nn.CrossEntropyLoss(weight=w)
    Xt = torch.tensor(Etr); yt = torch.tensor(ytr)
    for _ in range(400):
        opt.zero_grad(); crit(head(Xt), yt).backward(); opt.step()
    with torch.no_grad():
        y_pred = head(torch.tensor(Ete)).argmax(1).numpy()
    evaluate("EfficientNetV2-S", yte, y_pred, results)
    # save head + note for gradcam
    torch.save(head.state_dict(), os.path.join(OUT, "effnet_head.pt"))

# ---------------- 3. LBP + SVM ----------------
def lbp_features(path, grid=3, P=8):
    """Grid-based 8-neighbour LBP histogram (NumPy, no skimage). 256 bins/cell."""
    img = np.asarray(Image.open(path).convert("L").resize((128, 128)), dtype=np.int16)
    # 8 neighbours (clockwise from top-left)
    nb = [(-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)]
    c = img[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(nb):
        shifted = img[1+dy:img.shape[0]-1+dy, 1+dx:img.shape[1]-1+dx]
        code |= ((shifted >= c).astype(np.uint8) << bit)
    # grid histograms
    h, w = code.shape; feats = []
    for gy in range(grid):
        for gx in range(grid):
            cell = code[gy*h//grid:(gy+1)*h//grid, gx*w//grid:(gx+1)*w//grid]
            hist, _ = np.histogram(cell, bins=256, range=(0, 256))
            hist = hist.astype(np.float32); hist /= (hist.sum()+1e-6)
            feats.append(hist)
    return np.concatenate(feats)

def run_lbpsvm(Xtr, ytr, Xte, yte, results):
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import joblib
    Ftr = np.array([lbp_features(p) for p in Xtr])
    Fte = np.array([lbp_features(p) for p in Xte])
    clf = make_pipeline(StandardScaler(),
                        SVC(kernel="rbf", C=10, gamma="scale",
                            class_weight="balanced", probability=True))
    clf.fit(Ftr, ytr)
    y_pred = clf.predict(Fte)
    evaluate("LBP+SVM", yte, y_pred, results)
    joblib.dump(clf, os.path.join(OUT, "lbp_svm.joblib"))

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--skip", default="", help="comma list: yolo,effnet,lbpsvm")
    args = ap.parse_args()
    skip = set(s.strip() for s in args.skip.split(",") if s.strip())

    Xtr, ytr = load_split("train"); Xva, yva = load_split("val"); Xte, yte = load_split("test")
    print(f"train={len(ytr)} val={len(yva)} test={len(yte)}  "
          f"(test NV={int((yte==0).sum())} V={int((yte==1).sum())})")
    # fold val into train for the small classical/head models (yolo uses val internally)
    XtrC = Xtr + Xva; ytrC = np.concatenate([ytr, yva])

    results = {}
    if "lbpsvm" not in skip:
        print("\n===== LBP + SVM ====="); run_lbpsvm(XtrC, ytrC, Xte, yte, results)
    if "effnet" not in skip:
        print("\n===== EfficientNetV2-S ====="); run_effnet(XtrC, ytrC, Xte, yte, results)
    if "yolo" not in skip:
        print("\n===== YOLOv11n-cls ====="); run_yolo(Xte, yte, results, args.epochs)

    # markdown table
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump({"task": "venom_bite", "test_size": int(len(yte)), "models": results}, fh, indent=2)
    lines = ["# Venom bite-mark — model comparison\n",
             f"Test set: {len(yte)} images (NonVenomous={int((yte==0).sum())}, Venomous={int((yte==1).sum())})\n",
             "| Model | Acc | Macro-F1 | V recall | NV recall | V prec | NV prec |",
             "|---|---|---|---|---|---|---|"]
    for n, m in results.items():
        pc = m["per_class"]
        lines.append(f"| {n} | {m['accuracy']:.3f} | {m['macro']['f1']:.3f} | "
                     f"{pc['Venomous']['recall']:.3f} | {pc['NonVenomous']['recall']:.3f} | "
                     f"{pc['Venomous']['precision']:.3f} | {pc['NonVenomous']['precision']:.3f} |")
    open(os.path.join(OUT, "comparison.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n===== SUMMARY =====\n" + "\n".join(lines[3:]))
    print(f"\n-> {OUT}\\metrics.json, comparison.md, cm_*.png")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
