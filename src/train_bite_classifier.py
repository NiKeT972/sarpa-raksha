"""
Bite / No-Bite classifier (YOLO-cls) — SnakeGuard AI
Is this photo a snakebite wound, or not? Complements the bite DETECTOR:
  - detector  = localizes the mark + venom class (needs bounding boxes)
  - classifier= image-level "snakebite wound present?" gate (no boxes needed)
Data: data/bite_classification/{train,val}/{bite,no_bite}
  bite    = 974 augmented snakebite-mark photos (data/archive_indian_snakes_more.zip)
  no_bite = ~974 non-snakebite skin images sampled across Dermapp (normal skin, other
            skin conditions, insect bites as hard negatives)
Short defaults = CPU smoke run; raise epochs/imgsz for real training.
Usage:  python src/train_bite_classifier.py --epochs 5 --imgsz 128
"""
import os, argparse
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model", default=os.path.join(ROOT, "yolo11n-cls.pt"))  # local weight, works from any CWD
    args = ap.parse_args()

    data = os.path.join(ROOT, "data", "bite_classification")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[warn] pretrained '{args.model}' unavailable ({e}); training from scratch yaml.")
        model = YOLO("yolo11n-cls.yaml")

    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=os.path.join(ROOT, "models", "yolo"), name="bite_cls",
                exist_ok=True, verbose=True, plots=False)
    print("\nDone. Best weights -> models/yolo/bite_cls/weights/best.pt")

if __name__ == "__main__":
    main()
