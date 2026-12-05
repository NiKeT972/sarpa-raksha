"""
Bite-mark detector (YOLO detection) — SnakeGuard AI
Photo of the bite on skin -> localizes the mark + venomous/non-venomous class.
Feeds the venom-status + (with symptoms) severity side of the fusion.
NOTE: only ~65 images today — this is a smoke test that the pipeline runs; needs far more data to be useful.
Usage:  python src/train_bite.py --epochs 5 --imgsz 320
"""
import os, argparse
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default="yolo11n.pt")
    args = ap.parse_args()

    data = os.path.join(ROOT, "data", "bite_detection_yolo", "data.yaml")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[warn] could not load pretrained '{args.model}' ({e}); training from scratch yaml.")
        model = YOLO("yolo11n.yaml")

    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=os.path.join(ROOT, "models", "yolo"), name="bite_detect",
                exist_ok=True, verbose=True, plots=False)
    print("\nDone. Best weights -> models/yolo/bite_detect/weights/best.pt")

if __name__ == "__main__":
    main()
