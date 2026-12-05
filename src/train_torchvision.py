# -*- coding: utf-8 -*-
"""
Comparative training for the SNAKE-SPECIES task with modern torchvision architectures.
Adds ConvNeXt-Tiny and Swin-V2-Tiny alongside ResNet50 / EfficientNet-B3, so all four
can be benchmarked on the same data (data/species_classification, ImageFolder train/val).

*** Needs a GPU (e.g. Google Colab). *** On CPU these ~28M-param models train very slowly.
Do NOT point this at the 65-image bite-venom set — big models overfit tiny data (use LBP+SVM there).

Usage (Colab):  python src/train_torchvision.py --model convnext_tiny --epochs 30
                python src/train_torchvision.py --model swin_v2_t   --epochs 30
"""
import os, argparse, time, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "species_classification")

# arch -> (builder, weights, input size)
ARCH = {
    "resnet50":        (models.resnet50,        "ResNet50_Weights",        224),
    "efficientnet_b3": (models.efficientnet_b3, "EfficientNet_B3_Weights", 224),
    "convnext_tiny":   (models.convnext_tiny,   "ConvNeXt_Tiny_Weights",   224),
    "swin_v2_t":       (models.swin_v2_t,       "Swin_V2_T_Weights",       256),
}

def build(name, n_classes):
    builder, wname, _ = ARCH[name]
    weights = getattr(models, wname).DEFAULT
    model = builder(weights=weights)               # pretrained (needs internet on first run)
    # replace the classifier head for n_classes
    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    elif name == "efficientnet_b3":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    elif name == "convnext_tiny":
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_classes)
    elif name == "swin_v2_t":
        model.head = nn.Linear(model.head.in_features, n_classes)
    return model

def loaders(size, batch):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # augmentation (incl. the geometry/colour shifts recommended for skin-tone & pose robustness)
    tr = transforms.Compose([transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
                             transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
                             transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                             transforms.ToTensor(), norm])
    va = transforms.Compose([transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
                             transforms.ToTensor(), norm])
    tds = datasets.ImageFolder(os.path.join(DATA, "train"), tr)
    vds = datasets.ImageFolder(os.path.join(DATA, "val"), va)
    return (DataLoader(tds, batch, shuffle=True, num_workers=2),
            DataLoader(vds, batch, shuffle=False, num_workers=2), tds.classes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(ARCH))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu": print("WARNING: no GPU — these models are very slow on CPU. Use Colab.")

    size = ARCH[args.model][2]
    tr, va, classes = loaders(size, args.batch)
    model = build(args.model, len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    outdir = os.path.join(ROOT, "models", "torchvision", args.model); os.makedirs(outdir, exist_ok=True)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev); opt.zero_grad()
            loss = crit(model(x), y); loss.backward(); opt.step()
        sched.step()
        model.eval(); correct = total = 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(dev), y.to(dev)
                correct += (model(x).argmax(1) == y).sum().item(); total += y.numel()
        acc = correct / total
        print(f"epoch {ep:02d}/{args.epochs}  val_acc={acc:.3f}  ({time.time()-t0:.0f}s)")
        if acc > best:
            best = acc; torch.save({"model": args.model, "classes": classes,
                                    "state_dict": model.state_dict()}, os.path.join(outdir, "best.pt"))
    print(f"\nDone. Best val_acc={best:.3f}  ->  {outdir}/best.pt")

if __name__ == "__main__":
    main()
