# -*- coding: utf-8 -*-
"""
ASSISTED (human-in-the-loop) pre-labeling of unlabeled snakebite-wound images as
Venomous / Non-venomous, using ResNet50 + EfficientNet-V2-S (ImageNet-pretrained,
frozen backbones) with a small trainable linear head fitted on the 65 hand-labeled
images in data/bite_detection_yolo. Produces:
  - per-image proposed label + confidence from each model + an ENSEMBLE
  - a Grad-CAM overlay per image (shows WHERE the model looked -> fang marks vs background)
  - a review sheet (CSV + self-contained HTML) sorted so the least-certain go first

*** These are PROPOSALS ONLY. A human (the student + the medical practitioner on the
team) MUST verify/correct every label. 65 training images is far too few for the model
to be trusted on its own; this only speeds up expert review, it does not replace it. ***
"""
import os, sys, csv, argparse, numpy as np, torch, torch.nn as nn, cv2
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELED = os.path.join(ROOT, "data", "bite_detection_yolo")
CLASSES = ["NonVenomous", "Venomous"]          # 0, 1  (matches data.yaml)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ---------- data ----------
def labeled_set():
    """Return [(img_path, label_int)] from the YOLO detection labels.
    Image-level label = Venomous(1) if ANY box is venomous (fail-safe), else NonVenomous(0)."""
    items = []
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(LABELED, split, "images")
        lbl_dir = os.path.join(LABELED, split, "labels")
        if not os.path.isdir(img_dir):
            continue
        for img in sorted(os.listdir(img_dir)):
            if not img.lower().endswith(IMG_EXT):
                continue
            stem = os.path.splitext(img)[0]
            lf = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(lf):
                continue
            classes = []
            with open(lf) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        classes.append(int(float(line.split()[0])))
            if not classes:
                continue
            label = 1 if any(c == 1 for c in classes) else 0
            items.append((os.path.join(img_dir, img), label))
    return items

def unlabeled_set(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith(IMG_EXT)]

# ---------- models ----------
PRE = transforms.Compose([
    transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def load_backbone(name):
    """Return (feature_extractor_module, last_conv_layer_for_gradcam, feat_dim)."""
    if name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        last_conv = net.layer4[-1]
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "efficientnet_v2_s":
        net = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        last_conv = net.features[-1]
        feat_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
    else:
        raise ValueError(name)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, last_conv, feat_dim

def load_img(path):
    return Image.open(path).convert("RGB")

@torch.no_grad()
def embed(net, paths, dev):
    feats = []
    for i, p in enumerate(paths):
        x = PRE(load_img(p)).unsqueeze(0).to(dev)
        feats.append(net(x).cpu().numpy()[0])
        if (i + 1) % 100 == 0:
            print(f"    embedded {i+1}/{len(paths)}", flush=True)
    return np.array(feats, dtype=np.float32)

def train_head(feat_dim, X, y, dev, epochs=300, lr=1e-3):
    """Small L2-regularised linear head on frozen features (differentiable -> Grad-CAM-able)."""
    head = nn.Linear(feat_dim, 2).to(dev)
    Xt = torch.tensor(X, device=dev); yt = torch.tensor(y, device=dev)
    # class weights (compensate 25 vs 39 imbalance)
    counts = np.bincount(y, minlength=2)
    w = torch.tensor((counts.sum() / (2 * np.maximum(counts, 1))), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=5e-3)
    crit = nn.CrossEntropyLoss(weight=w)
    for _ in range(epochs):
        opt.zero_grad(); loss = crit(head(Xt), yt); loss.backward(); opt.step()
    return head

# ---------- grad-cam ----------
def gradcam(net, last_conv, head, pil_img, dev, cls_idx=None):
    acts, grads = {}, {}
    h1 = last_conv.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = last_conv.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    x = PRE(pil_img).unsqueeze(0).to(dev).requires_grad_(True)
    with torch.enable_grad():
        feat = net(x)
        logits = head(feat)
        probs = logits.softmax(1)[0].detach().cpu().numpy()
        if cls_idx is None:
            cls_idx = int(logits.argmax(1))
        net.zero_grad(); head.zero_grad()
        logits[0, cls_idx].backward()
    A, G = acts["v"][0], grads["v"][0]                 # [C,H,W]
    cam = torch.relu((G.mean(dim=(1, 2))[:, None, None] * A).sum(0))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam.detach().cpu().numpy(), cls_idx, probs

def save_overlay(pil_img, cam, out_path, label_txt):
    rgb = np.array(pil_img.resize((256, 256)))[:, :, ::-1].copy()   # to BGR
    cam = cv2.resize(cam, (256, 256))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    ov = cv2.addWeighted(rgb, 0.55, heat, 0.45, 0)
    cv2.putText(ov, label_txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.imwrite(out_path, ov)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlabeled", default=os.path.join(ROOT, "data", "_staging_archive"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "_venom_prelabel_review"))
    ap.add_argument("--limit", type=int, default=0, help="cap unlabeled images (0=all, for smoke tests)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")

    lab = labeled_set()
    lab_paths = [p for p, _ in lab]; y = np.array([l for _, l in lab])
    print(f"labeled images: {len(lab)}  (NonVenomous={int((y==0).sum())}, Venomous={int((y==1).sum())})")
    unl = unlabeled_set(args.unlabeled)
    if args.limit:
        unl = unl[:args.limit]
    print(f"unlabeled to pre-label: {len(unl)}")

    os.makedirs(args.out, exist_ok=True)
    cam_dir = os.path.join(args.out, "gradcam"); os.makedirs(cam_dir, exist_ok=True)

    per_model_probs = {}          # name -> (N_unl, 2) venom-prob
    backbones = {}
    for name in ("resnet50", "efficientnet_v2_s"):
        print(f"\n=== {name} ===")
        net, last_conv, fd = load_backbone(name); net.to(dev)
        print("  embedding labeled...");   Xl = embed(net, lab_paths, dev)
        print("  training linear head..."); head = train_head(fd, Xl, y, dev)
        # leave-one-out-ish sanity: train acc
        with torch.no_grad():
            tr_pred = head(torch.tensor(Xl, device=dev)).argmax(1).cpu().numpy()
        print(f"  train acc (optimistic): {(tr_pred==y).mean():.3f}")
        print("  embedding unlabeled...");  Xu = embed(net, unl, dev)
        with torch.no_grad():
            pu = head(torch.tensor(Xu, device=dev)).softmax(1).cpu().numpy()
        per_model_probs[name] = pu
        backbones[name] = (net, last_conv, head)

    # ---------- ensemble ----------
    ens = np.mean(list(per_model_probs.values()), axis=0)     # (N,2)
    ens_lbl = ens.argmax(1)
    ens_conf = ens.max(1)
    r_lbl = per_model_probs["resnet50"].argmax(1)
    e_lbl = per_model_probs["efficientnet_v2_s"].argmax(1)
    agree = (r_lbl == e_lbl)

    # ---------- grad-cam (use resnet50; most interpretable) on ALL, label by ensemble ----------
    print("\n=== Grad-CAM overlays (resnet50) ===")
    net, last_conv, head = backbones["resnet50"]
    rows = []
    for i, p in enumerate(unl):
        pil = load_img(p)
        cam, _, _ = gradcam(net, last_conv, head, pil, dev, cls_idx=int(ens_lbl[i]))
        fn = os.path.basename(p)
        lbl = CLASSES[ens_lbl[i]]
        cam_name = "cam_" + os.path.splitext(fn)[0] + ".jpg"
        save_overlay(pil, cam, os.path.join(cam_dir, cam_name),
                     f"{lbl} {ens_conf[i]*100:.0f}%{'' if agree[i] else ' DISAGREE'}")
        rows.append(dict(
            file=fn, proposed=lbl, ensemble_conf=round(float(ens_conf[i]), 3),
            resnet50=CLASSES[r_lbl[i]], resnet50_conf=round(float(per_model_probs["resnet50"][i].max()), 3),
            effnet=CLASSES[e_lbl[i]], effnet_conf=round(float(per_model_probs["efficientnet_v2_s"][i].max()), 3),
            models_agree=bool(agree[i]), gradcam=os.path.join("gradcam", cam_name),
            verified_label="", notes=""))
        if (i + 1) % 100 == 0:
            print(f"    gradcam {i+1}/{len(unl)}", flush=True)

    # sort: disagreements first, then lowest confidence (most need human eyes)
    rows.sort(key=lambda r: (r["models_agree"], r["ensemble_conf"]))

    csv_path = os.path.join(args.out, "review_sheet.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)

    # summary
    nV = int((ens_lbl == 1).sum()); nN = int((ens_lbl == 0).sum())
    nDis = int((~agree).sum()); nLow = int((ens_conf < 0.6).sum())
    print(f"\n===== SUMMARY =====")
    print(f"  proposed Venomous     : {nV}")
    print(f"  proposed NonVenomous  : {nN}")
    print(f"  models DISAGREE       : {nDis}  (review first)")
    print(f"  low confidence (<0.60): {nLow}")
    print(f"  review CSV  : {csv_path}")
    print(f"  gradcam dir : {cam_dir}")
    build_html(rows, args.out)
    print(f"  review HTML : {os.path.join(args.out, 'review.html')}")
    print("\n*** PROPOSALS ONLY — student + medical practitioner must verify every row. ***")

def build_html(rows, out):
    cells = []
    for r in rows:
        flag = "" if r["models_agree"] else " style='outline:3px solid #d33'"
        cells.append(
            f"<div class=card{flag}><img src='{r['gradcam']}' loading=lazy>"
            f"<div class=m><b>{r['proposed']}</b> {int(r['ensemble_conf']*100)}%"
            f"{'' if r['models_agree'] else ' ⚠DISAGREE'}<br>"
            f"<small>R50:{r['resnet50']} {int(r['resnet50_conf']*100)}% · "
            f"ENet:{r['effnet']} {int(r['effnet_conf']*100)}%</small><br>"
            f"<small>{r['file']}</small></div></div>")
    html = ("<!doctype html><meta charset=utf-8><title>Venom pre-label review</title>"
            "<style>body{font-family:system-ui;background:#111;color:#eee;margin:12px}"
            "h1{font-size:18px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}"
            ".card{background:#1c1c1c;border-radius:8px;padding:6px}.card img{width:100%;border-radius:4px}"
            ".m{font-size:13px;margin-top:4px;line-height:1.35}small{color:#aaa}</style>"
            "<h1>Venom pre-label review — PROPOSALS ONLY, verify every image "
            "(red outline = the two models disagree; sorted disagreements &amp; low-confidence first)</h1>"
            "<div class=grid>" + "".join(cells) + "</div>")
    with open(os.path.join(out, "review.html"), "w", encoding="utf-8") as fh:
        fh.write(html)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
