"""
Snake species classifier v2 (YOLO-cls) — SnakeGuard AI
v2 = v1 data + real-world iNaturalist Maharashtra photos, to fix the krait<->wolf-snake
confusion and close the clean-web-image vs messy-field-photo domain gap.

Pipeline:
  1. Merge data/species_classification (web) + data/inaturalist_maharashtra (real, CC-licensed),
     reconciling iNat folder names -> training class names. iNat photos are split 80/20 so the
     VAL set now contains real-world photos too (a more honest test). iNat files are prefixed
     "inat_" so eval can separate web-only vs real-world performance.
  2. Class-balance the TRAIN set by oversampling minorities up to --target.
  3. Train YOLO-cls -> models/yolo/species_v2.

Usage:  python src/train_species_v2.py --epochs 25 --imgsz 160 --target 300
"""
import os, argparse, random, shutil, glob
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB  = os.path.join(ROOT, "data", "species_classification")
INAT = os.path.join(ROOT, "data", "inaturalist_maharashtra")
DST  = os.path.join(ROOT, "data", "species_classification_v2")
random.seed(42)
IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# iNat folder -> training class name
NAME_MAP = {
    "Indian_Cobra":"Indian_Cobra", "Common_Krait":"Common_Krait",
    "Russells_Viper":"Russells_Viper", "Saw_Scaled_Viper":"Saw_Scaled_Viper",
    "Bamboo_Pit_Viper":"Pit_Viper", "Indian_Rat_Snake":"Indian_Rat_Snake",
    "Common_Wolf_Snake":"Common_Wolf_Snake", "Checkered_Keelback":"Keelback",
    "Indian_Rock_Python":"Indian_Python", "Common_Sand_Boa":"Indian_Sand_Boa",
    "Common_Trinket":"Common_Trinket", "Banded_Racer":"Racer_Snake",
    "Common_Cat_Snake":"Indian_Cat_Snake", "Common_Kukri":"Kukri_Snake",
}

def imgs_in(d):
    return [f for f in os.listdir(d) if f.lower().endswith(IMG)] if os.path.isdir(d) else []

def build_merged():
    if os.path.isdir(DST): shutil.rmtree(DST)
    # 1) base: copy original web train/val as-is
    for split in ("train", "val"):
        for cls in os.listdir(os.path.join(WEB, split)):
            s = os.path.join(WEB, split, cls); d = os.path.join(DST, split, cls)
            os.makedirs(d, exist_ok=True)
            for f in imgs_in(s): shutil.copy2(os.path.join(s, f), os.path.join(d, f))
    # 2) add iNat photos, split 80/20, prefixed inat_
    added = {}
    for folder, cls in NAME_MAP.items():
        src = os.path.join(INAT, folder)
        files = imgs_in(src)
        if not files: continue
        random.shuffle(files)
        ntr = int(len(files) * 0.8)
        for i, f in enumerate(files):
            split = "train" if i < ntr else "val"
            d = os.path.join(DST, split, cls); os.makedirs(d, exist_ok=True)
            shutil.copy2(os.path.join(src, f), os.path.join(d, f"inat_{f}"))
        added[cls] = added.get(cls, 0) + len(files)
    # report
    print("class                     web_tr  +iNat  ->  v2_train / v2_val")
    for cls in sorted(os.listdir(os.path.join(DST, "train"))):
        tr = len(imgs_in(os.path.join(DST, "train", cls)))
        va = len(imgs_in(os.path.join(DST, "val", cls)))
        print(f"  {cls:24s} {va:4d}val  +{added.get(cls,0):4d}iNat  ->  {tr:4d} / {va}")

def balance_train(target):
    for cls in os.listdir(os.path.join(DST, "train")):
        d = os.path.join(DST, "train", cls)
        files = imgs_in(d)
        if not files: continue
        i = 0
        while len(imgs_in(d)) < target:
            src_f = random.choice(files); base, ext = os.path.splitext(src_f)
            shutil.copy2(os.path.join(d, src_f), os.path.join(d, f"{base}_dup{i}{ext}")); i += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--target", type=int, default=300)
    # absolute path to the LOCAL pretrained weight -> works from any CWD, never tries to download
    ap.add_argument("--model", default=os.path.join(ROOT, "yolo11n-cls.pt"))
    args = ap.parse_args()

    print("Merging web + iNaturalist photos...")
    build_merged()
    print(f"\nClass-balancing train to {args.target}/class...")
    balance_train(args.target)

    try: model = YOLO(args.model)
    except Exception as e:
        print(f"[warn] pretrained unavailable ({e}); scratch yaml."); model = YOLO("yolo11n-cls.yaml")
    model.train(data=DST, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=os.path.join(ROOT, "models", "yolo"), name="species_v2",
                exist_ok=True, verbose=True, plots=True)
    print("\nDone. Best weights -> models/yolo/species_v2/weights/best.pt")

if __name__ == "__main__":
    main()
