"""
WOUND CLASSIFICATION — run the trained bite/no-bite model on any photo.
Usage:  python src/predict_wound.py <path-to-skin-photo.jpg>
Answers: is this a snakebite wound, or not?  (with confidence)
"""
import sys, os
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "models", "yolo", "bite_cls", "weights", "best.pt")

if len(sys.argv) < 2:
    print("Usage: python src/predict_wound.py <image>"); sys.exit(1)
img = sys.argv[1]
if not os.path.exists(img):
    print(f"File not found: {img}"); sys.exit(1)

model = YOLO(W)
r = model.predict(img, verbose=False)[0]
names, probs = r.names, r.probs
label = names[probs.top1]; conf = probs.top1conf.item()
pretty = {"bite": "SNAKEBITE WOUND", "no_bite": "NOT a snakebite"}

print(f"\n  SKIN PHOTO: {os.path.basename(img)}")
print("  " + "-"*40)
for idx in probs.top5[:len(names)]:
    print(f"    {pretty.get(names[idx], names[idx]):18s} {probs.data[idx].item()*100:5.1f}%")
print("  " + "-"*40)
print(f"  => {pretty.get(label, label)}  ({conf*100:.1f}%)")
print("  (this model is a gate: 'is it a snakebite?' — venom/severity come from")
print("   species ID + the questionnaire, not the wound photo alone)")
