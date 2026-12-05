"""
SNAKE IDENTIFICATION — run the trained species model on any photo.
Usage:  python src/predict_snake.py <path-to-snake-photo.jpg>
Prints the top-5 most likely species with confidence.
"""
import sys, os
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "models", "yolo", "species_v2", "weights", "best.pt")

if len(sys.argv) < 2:
    print("Usage: python src/predict_snake.py <image>"); sys.exit(1)
img = sys.argv[1]
if not os.path.exists(img):
    print(f"File not found: {img}"); sys.exit(1)

model = YOLO(W)
r = model.predict(img, verbose=False)[0]
names, probs = r.names, r.probs

print(f"\n  SNAKE PHOTO: {os.path.basename(img)}")
print("  " + "-"*40)
print("  Top-5 species guesses:")
for rank, (idx, conf) in enumerate(zip(probs.top5, probs.top5conf.tolist()), 1):
    print(f"    {rank}. {names[idx]:26s} {conf*100:5.1f}%")
best = names[probs.top1]
print("  " + "-"*40)
print(f"  => Best guess: {best}  ({probs.top1conf.item()*100:.1f}%)")
if probs.top1conf.item() < 0.55:
    print("  (low confidence -> app would show the top-5 gallery for the user to pick)")
