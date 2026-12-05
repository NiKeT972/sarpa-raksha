# -*- coding: utf-8 -*-
"""
Grad-CAM for a YOLO11n-cls model — checks whether the model looks at the WOUND or the background.
Saves heatmap overlays to models/metrics/gradcam/.
Usage:  python src/gradcam_yolo.py --weights models/yolo/bite_cls/weights/best.pt --src data/bite_classification/val/bite --n 6
"""
import os, sys, argparse, cv2, numpy as np, torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def gradcam_one(net, seq, target_layer, tensor, cls_idx):
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    net.zero_grad()
    tensor = tensor.clone().requires_grad_(True)
    with torch.enable_grad():
        out = net(tensor)                        # logits [1, nc]
        if isinstance(out, (tuple, list)): out = out[0]
        out = out.reshape(1, -1)
        if cls_idx is None: cls_idx = int(out.argmax(1))
        out[0, cls_idx].backward()
    A, G = acts["v"][0], grads["v"][0]        # [C,H,W]
    w = G.mean(dim=(1, 2))
    cam = torch.relu((w[:, None, None] * A).sum(0))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam.detach().cpu().numpy(), cls_idx, out.softmax(1)[0].detach().tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models/yolo/bite_cls/weights/best.pt"))
    ap.add_argument("--src", default=os.path.join(ROOT, "data/bite_classification/val/bite"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--imgsz", type=int, default=128)
    args = ap.parse_args()

    m = YOLO(args.weights); net = m.model.float().eval()
    for p in net.parameters(): p.requires_grad_(True)
    seq = net.model                    # nn.Sequential of layers; last is the Classify head
    target_layer = seq[-2]             # last backbone block before the head
    names = net.names if hasattr(net, "names") else {0: "0", 1: "1"}

    outdir = os.path.join(ROOT, "models", "metrics", "gradcam"); os.makedirs(outdir, exist_ok=True)
    files = [f for f in sorted(os.listdir(args.src)) if f.lower().endswith((".jpg", ".jpeg", ".png"))][:args.n]
    for f in files:
        img = cv2.cvtColor(cv2.imread(os.path.join(args.src, f)), cv2.COLOR_BGR2RGB)
        r = cv2.resize(img, (args.imgsz, args.imgsz))
        t = torch.from_numpy(r).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        cam, cls, probs = gradcam_one(net, seq, target_layer, t, None)
        cam = cv2.resize(cam, (args.imgsz, args.imgsz))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(r, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
        overlay = cv2.resize(overlay, (256, 256), interpolation=cv2.INTER_NEAREST)
        label = f"{names.get(cls, cls)} {probs[cls]*100:.0f}%"
        cv2.putText(overlay, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out = os.path.join(outdir, "cam_" + f.rsplit(".", 1)[0] + ".jpg")
        cv2.imwrite(out, overlay)
        print(f"  {f:40s} -> pred {names.get(cls,cls):8s} ({probs[cls]*100:.0f}%)  saved {os.path.basename(out)}")
    print("\nGrad-CAM overlays saved ->", outdir)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
