# -*- coding: utf-8 -*-
"""Grad-CAM verification for the two DEEP venom models on venom_bite/test images:
  - EfficientNetV2-S (frozen backbone + trained head from models/venom_compare/effnet_head.pt)
  - YOLOv11n-cls     (models/venom_compare/yolo/weights/best.pt)
Shows WHERE each model looks (should be the fang punctures, not skin/background).
Saves side-by-side overlays to models/venom_compare/gradcam/."""
import os, sys, argparse, numpy as np, cv2, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "venom_compare")
CLASSES = ["NonVenomous", "Venomous"]
PRE = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def cam_to_overlay(rgb256, cam, label):
    cam = cv2.resize(cam, (256, 256))
    heat = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    ov = cv2.addWeighted(rgb256[:, :, ::-1].copy(), 0.55, heat, 0.45, 0)
    cv2.putText(ov, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return ov

def effnet_cam(net, last_conv, head, pil):
    acts, grads = {}, {}
    h1 = last_conv.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = last_conv.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    x = PRE(pil).unsqueeze(0).requires_grad_(True)
    with torch.enable_grad():
        logit = head(net(x)); cls = int(logit.argmax(1)); prob = logit.softmax(1)[0, cls].item()
        net.zero_grad(); head.zero_grad(); logit[0, cls].backward()
    A, G = acts["v"][0], grads["v"][0]
    cam = torch.relu((G.mean(dim=(1, 2))[:, None, None]*A).sum(0))
    cam = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
    h1.remove(); h2.remove()
    return cam.detach().numpy(), cls, prob

def yolo_cam(net, seq, target, tensor):
    acts, grads = {}, {}
    h1 = target.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = target.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    net.zero_grad(); t = tensor.clone().requires_grad_(True)
    with torch.enable_grad():
        out = net(t)
        if isinstance(out, (tuple, list)): out = out[0]
        out = out.reshape(1, -1); cls = int(out.argmax(1)); prob = out.softmax(1)[0, cls].item()
        out[0, cls].backward()
    A, G = acts["v"][0], grads["v"][0]
    cam = torch.relu((G.mean(dim=(1, 2))[:, None, None]*A).sum(0))
    cam = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
    h1.remove(); h2.remove()
    return cam.detach().numpy(), cls, prob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "venom_bite", "test"))
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    cam_dir = os.path.join(OUT, "gradcam"); os.makedirs(cam_dir, exist_ok=True)

    # gather a few test images from each class
    files = []
    for c in CLASSES:
        d = os.path.join(args.src, c)
        for f in sorted(os.listdir(d))[:args.n//2]:
            files.append((os.path.join(d, f), c))

    # EfficientNet
    en = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    fd = en.classifier[1].in_features; en.classifier = nn.Identity(); en.eval()
    for p in en.parameters(): p.requires_grad_(True)
    en_last = en.features[-1]
    head = nn.Linear(fd, 2); head.load_state_dict(torch.load(os.path.join(OUT, "effnet_head.pt")))

    # YOLO
    from ultralytics import YOLO
    ym = YOLO(os.path.join(OUT, "yolo", "weights", "best.pt"))
    ynet = ym.model.float().eval()
    for p in ynet.parameters(): p.requires_grad_(True)
    yseq = ynet.model; ytar = yseq[-2]; ynames = ynet.names

    for path, true_c in files:
        pil = Image.open(path).convert("RGB"); rgb = np.array(pil.resize((256, 256)))
        ec, ecls, ep = effnet_cam(en, en_last, head, pil)
        eov = cam_to_overlay(rgb, ec, f"ENet:{CLASSES[ecls]} {ep*100:.0f}%")
        r = cv2.resize(rgb[:, :, ::-1], (128, 128))
        yt = torch.from_numpy(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1).unsqueeze(0)/255.0
        yc, ycls, yp = yolo_cam(ynet, yseq, ytar, yt)
        yov = cam_to_overlay(rgb, yc, f"YOLO:{ynames[ycls]} {yp*100:.0f}%")
        orig = cv2.putText(rgb[:, :, ::-1].copy(), f"true:{true_c}", (6, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        combo = np.hstack([orig, eov, yov])
        fn = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(cam_dir, f"venomcam_{true_c}_{fn}.jpg"), combo)
        print(f"  {true_c:12s} {os.path.basename(path):28s} ENet={CLASSES[ecls]} YOLO={ynames[ycls]}")
    print("\nGrad-CAM (orig | EfficientNet | YOLO) ->", cam_dir)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
