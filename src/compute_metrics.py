"""
Full metrics for the SnakeGuard image models:
 - Snake ID (species_v2) on the web val set  (15 classes)
 - Wound gate (bite_cls) on the bite val set  (2 classes)
Prints sklearn classification_report (accuracy + per-class precision/recall/F1)
and saves a confusion-matrix PNG for each into models/metrics/.
"""
import os, sys
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "models", "metrics"); os.makedirs(OUT, exist_ok=True)
IMG  = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def evaluate(weights, val_dir, title, short=None, figsize=(9,8)):
    model = YOLO(weights)
    y_true, y_pred = [], []
    for cls in sorted(os.listdir(val_dir)):
        d = os.path.join(val_dir, cls)
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if not f.lower().endswith(IMG): continue
            r = model.predict(os.path.join(d, f), verbose=False)[0]
            y_true.append(cls); y_pred.append(r.names[int(r.probs.top1)])
    labels = sorted(set(y_true) | set(y_pred))
    print("\n" + "="*70 + f"\n{title}\n" + "="*70)
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0, digits=3))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp_labels = [ (short(l) if short else l) for l in labels ]
    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay(cm, display_labels=disp_labels).plot(
        ax=ax, cmap="Greens", colorbar=False, xticks_rotation=90, values_format="d")
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    path = os.path.join(OUT, title.split("(")[0].strip().replace(" ", "_") + "_confusion_matrix.png")
    plt.savefig(path, dpi=130); plt.close()
    print("Confusion matrix saved ->", path)

# short labels for the 15-species matrix so axes stay readable
def shorten(n): return n.replace("_", " ").replace("Common ", "").replace("Indian ", "")[:14]

evaluate(os.path.join(ROOT, "models","yolo","species_v2","weights","best.pt"),
         os.path.join(ROOT, "data","species_classification","val"),
         "Snake ID (species_v2, web val)", short=shorten, figsize=(10,9))

evaluate(os.path.join(ROOT, "models","yolo","bite_cls","weights","best.pt"),
         os.path.join(ROOT, "data","bite_classification","val"),
         "Wound gate (bite_cls)", figsize=(5,4.5))
print("\nDONE.")
