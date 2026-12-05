"""
Snake-photo species classifier (YOLO-cls) — SnakeGuard AI
Photo of the snake -> species -> antivenom. Trains on data/species_classification (ImageFolder train/val).
Short defaults = "prove the pipeline" smoke run on CPU; raise epochs/imgsz for real training (ideally GPU).
Usage:  python src/train_species.py --epochs 3 --imgsz 96
"""
import os, argparse
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=96)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model", default="yolo11n-cls.pt")   # falls back to scratch if offline
    args = ap.parse_args()

    data = os.path.join(ROOT, "data", "species_classification")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[warn] could not load pretrained '{args.model}' ({e}); training from scratch yaml.")
        model = YOLO("yolo11n-cls.yaml")

    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=os.path.join(ROOT, "models", "yolo"), name="species_cls",
                exist_ok=True, verbose=True, plots=False)
    print("\nDone. Best weights -> models/yolo/species_cls/weights/best.pt")

if __name__ == "__main__":
    main()
