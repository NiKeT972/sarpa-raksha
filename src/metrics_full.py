"""Full metrics incl. per-class TP/TN/FP/FN -> models/metrics/metrics.json (used by proposal/ppt)."""
import os, sys, json
import numpy as np
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "models", "metrics"); os.makedirs(OUT, exist_ok=True)
IMG  = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def collect(weights, val):
    m = YOLO(weights); yt, yp = [], []
    for cls in sorted(os.listdir(val)):
        d = os.path.join(val, cls)
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if not f.lower().endswith(IMG): continue
            r = m.predict(os.path.join(d, f), verbose=False)[0]
            yt.append(cls); yp.append(r.names[int(r.probs.top1)])
    return yt, yp

def analyse(yt, yp):
    labels = sorted(set(yt) | set(yp))
    cm = confusion_matrix(yt, yp, labels=labels); total = int(cm.sum())
    P, R, F, S = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    rows = []
    for i, l in enumerate(labels):
        TP = int(cm[i, i]); FP = int(cm[:, i].sum() - TP); FN = int(cm[i, :].sum() - TP)
        TN = total - TP - FP - FN
        rows.append(dict(label=l, precision=round(float(P[i]), 3), recall=round(float(R[i]), 3),
                         f1=round(float(F[i]), 3), support=int(S[i]), TP=TP, FP=FP, FN=FN, TN=TN))
    acc = round(float(np.trace(cm) / total), 3)
    mP, mR, mF, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    return dict(labels=labels, accuracy=acc, macro=dict(precision=round(float(mP),3), recall=round(float(mR),3), f1=round(float(mF),3)),
                total=total, per_class=rows, confusion=cm.tolist())

out = {}
print("Scoring Snake ID (species_v2, web val)...")
yt, yp = collect(os.path.join(ROOT,"models","yolo","species_v2","weights","best.pt"),
                 os.path.join(ROOT,"data","species_classification","val"))
out["snake_id"] = analyse(yt, yp)

print("Scoring Wound gate (bite_cls)...")
yt, yp = collect(os.path.join(ROOT,"models","yolo","bite_cls","weights","best.pt"),
                 os.path.join(ROOT,"data","bite_classification","val"))
out["wound"] = analyse(yt, yp)

json.dump(out, open(os.path.join(OUT,"metrics.json"),"w"), indent=2)

# print summaries
for key,title in [("snake_id","SNAKE ID (species_v2, web val)"),("wound","WOUND GATE (bite_cls)")]:
    d=out[key]; print(f"\n===== {title} =====  accuracy={d['accuracy']}  (n={d['total']})")
    print(f"{'class':26s} {'P':>6}{'R':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>6}")
    for r in d["per_class"]:
        print(f"{r['label']:26s} {r['precision']:6.3f}{r['recall']:7.3f}{r['f1']:7.3f}{r['TP']:5d}{r['FP']:5d}{r['FN']:5d}{r['TN']:6d}")
print("\nSaved -> models/metrics/metrics.json")
