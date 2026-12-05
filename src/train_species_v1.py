"""
Snake species classifier v1 (YOLO-cls) — SnakeGuard AI
Proper first training run with CLASS BALANCING to protect the medically-critical
minority species (krait, cobra) from being swamped by rat snake / racer.

Approach: oversample each TRAIN class up to `--target` by copying (ultralytics augmentation
varies the duplicates at train time). VAL is left untouched for an honest evaluation.
Builds data/species_classification_balanced/ then trains.

Usage:  python src/train_species_v1.py --epochs 20 --imgsz 160 --target 250
"""
import os, argparse, random, shutil
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(ROOT, "data", "species_classification")
DST  = os.path.join(ROOT, "data", "species_classification_balanced")
random.seed(42)
IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def build_balanced(target):
    if os.path.isdir(DST): shutil.rmtree(DST)
    # VAL: straight copy (never oversample the eval set)
    for cls in os.listdir(os.path.join(SRC, "val")):
        s = os.path.join(SRC, "val", cls); d = os.path.join(DST, "val", cls)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(s):
            if f.lower().endswith(IMG): shutil.copy2(os.path.join(s, f), os.path.join(d, f))
    # TRAIN: copy originals, then oversample up to target
    report = []
    for cls in os.listdir(os.path.join(SRC, "train")):
        s = os.path.join(SRC, "train", cls); d = os.path.join(DST, "train", cls)
        os.makedirs(d, exist_ok=True)
        imgs = [f for f in os.listdir(s) if f.lower().endswith(IMG)]
        for f in imgs: shutil.copy2(os.path.join(s, f), os.path.join(d, f))
        orig = len(imgs); i = 0
        while len(os.listdir(d)) < target and orig > 0:
            src_f = random.choice(imgs)
            base, ext = os.path.splitext(src_f)
            shutil.copy2(os.path.join(s, src_f), os.path.join(d, f"{base}_dup{i}{ext}"))
            i += 1
        report.append((cls, orig, len(os.listdir(d))))
    print("class                     orig -> balanced")
    for c, o, b in sorted(report): print(f"  {c:24s} {o:4d} -> {b}")
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--target", type=int, default=250)
    ap.add_argument("--model", default=os.path.join(ROOT, "yolo11n-cls.pt"))  # local weight, works from any CWD
    args = ap.parse_args()

    print(f"Building class-balanced dataset (target {args.target}/class)...")
    build_balanced(args.target)

    try: model = YOLO(args.model)
    except Exception as e:
        print(f"[warn] pretrained unavailable ({e}); scratch yaml."); model = YOLO("yolo11n-cls.yaml")

    model.train(data=DST, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=os.path.join(ROOT, "models", "yolo"), name="species_v1",
                exist_ok=True, verbose=True, plots=True)
    print("\nDone. Best weights -> models/yolo/species_v1/weights/best.pt")

if __name__ == "__main__":
    main()
