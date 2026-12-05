"""Per-class accuracy for species_v1 on the untouched val set (esp. the medically-critical species)."""
import os
from collections import defaultdict
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL  = os.path.join(ROOT, "data", "species_classification", "val")
W    = os.path.join(ROOT, "models", "yolo", "species_v1", "weights", "best.pt")
CRITICAL = {"Common_Krait", "Indian_Cobra", "Russells_Viper", "Saw_Scaled_Viper"}
IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

model = YOLO(W)
tot = defaultdict(int); cor = defaultdict(int)
for cls in sorted(os.listdir(VAL)):
    cdir = os.path.join(VAL, cls)
    if not os.path.isdir(cdir): continue
    for f in os.listdir(cdir):
        if not f.lower().endswith(IMG): continue
        r = model.predict(os.path.join(cdir, f), verbose=False)[0]
        pred = r.names[int(r.probs.top1)]
        tot[cls] += 1; cor[cls] += (pred == cls)

print(f"\n{'species':26s} {'acc':>6s}  {'n':>4s}")
print("-"*42)
allc = alln = 0
for cls in sorted(tot):
    a = cor[cls]/tot[cls]; allc += cor[cls]; alln += tot[cls]
    flag = "  <-- medically critical" if cls in CRITICAL else ""
    print(f"{cls:26s} {a:6.2f}  {tot[cls]:4d}{flag}")
print("-"*42)
print(f"{'OVERALL':26s} {allc/alln:6.2f}  {alln:4d}")
print(f"\nBig Four mean acc: {sum(cor[c]/tot[c] for c in CRITICAL if tot[c])/sum(1 for c in CRITICAL if tot[c]):.2f}")
