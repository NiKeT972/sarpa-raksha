"""
Evaluate species_v2 three ways:
  (A) WEB-only val  = data/species_classification/val      -> direct apples-to-apples vs v1 (0.82)
  (B) REAL-world val = inat_ photos in species_classification_v2/val -> field-photo performance
  (C) per-class on the full v2 val, spotlighting krait & wolf snake
"""
import os
from collections import defaultdict
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W    = os.path.join(ROOT, "models", "yolo", "species_v2", "weights", "best.pt")
WEBVAL = os.path.join(ROOT, "data", "species_classification", "val")
V2VAL  = os.path.join(ROOT, "data", "species_classification_v2", "val")
CRITICAL = {"Common_Krait", "Indian_Cobra", "Russells_Viper", "Saw_Scaled_Viper"}
IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
model = YOLO(W)

def evaluate(val_root, only=None, label=""):
    tot = defaultdict(int); cor = defaultdict(int)
    for cls in sorted(os.listdir(val_root)):
        cdir = os.path.join(val_root, cls)
        if not os.path.isdir(cdir): continue
        for f in os.listdir(cdir):
            if not f.lower().endswith(IMG): continue
            if only == "web"  and f.startswith("inat_"): continue
            if only == "inat" and not f.startswith("inat_"): continue
            r = model.predict(os.path.join(cdir, f), verbose=False)[0]
            pred = r.names[int(r.probs.top1)]
            tot[cls] += 1; cor[cls] += (pred == cls)
    n = sum(tot.values()); c = sum(cor.values())
    return tot, cor, (c/n if n else 0), n

print("="*50)
_, _, accA, nA = evaluate(WEBVAL, label="web")
print(f"(A) WEB-only val  : acc {accA:.3f}   (n={nA})   [v1 was 0.82]")
_, _, accB, nB = evaluate(V2VAL, only="inat", label="inat")
print(f"(B) REAL-world val: acc {accB:.3f}   (n={nB})   [iNat field photos]")

print("\n(C) Per-class on full v2 val:")
tot, cor, accC, nC = evaluate(V2VAL, label="full")
print(f"{'species':26s} {'acc':>6s} {'n':>4s}")
print("-"*40)
for cls in sorted(tot):
    flag = "  <-- critical" if cls in CRITICAL else ""
    print(f"{cls:26s} {cor[cls]/tot[cls]:6.2f} {tot[cls]:4d}{flag}")
print("-"*40)
print(f"{'OVERALL':26s} {accC:6.2f} {nC:4d}")
print(f"\nKrait: {cor['Common_Krait']/max(tot['Common_Krait'],1):.2f}  |  "
      f"Wolf_Snake: {cor['Common_Wolf_Snake']/max(tot['Common_Wolf_Snake'],1):.2f}  "
      f"(v1 was 0.77 / 0.64)")
