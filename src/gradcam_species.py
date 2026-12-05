# -*- coding: utf-8 -*-
"""Grad-CAM for the EfficientNetV2-S species head (models/species_compare/effnet_species_head.pt).
Verifies the model looks at the SNAKE (body/head/pattern), not the background.
Saves overlays to models/species_compare/gradcam/."""
import os, sys, argparse, numpy as np, cv2, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPE = os.path.join(ROOT, "models", "species_compare")
DATA = os.path.join(ROOT, "data", "species_classification", "val")
PRE = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_class", type=int, default=1)
    args = ap.parse_args()
    ck = torch.load(os.path.join(SPE, "effnet_species_head.pt"))
    classes = ck["classes"]; nC = len(classes)
    net = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    fd = net.classifier[1].in_features; net.classifier = nn.Identity(); net.eval()
    for p in net.parameters(): p.requires_grad_(True)
    last = net.features[-1]
    head = nn.Linear(fd, nC); head.load_state_dict(ck["head"])
    out = os.path.join(SPE, "gradcam"); os.makedirs(out, exist_ok=True)

    for c in classes:
        d = os.path.join(DATA, c)
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d))[:args.per_class]:
            pil = Image.open(os.path.join(d, f)).convert("RGB")
            acts, grads = {}, {}
            h1 = last.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
            h2 = last.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
            x = PRE(pil).unsqueeze(0).requires_grad_(True)
            with torch.enable_grad():
                lo = head(net(x)); cls = int(lo.argmax(1)); prob = lo.softmax(1)[0, cls].item()
                net.zero_grad(); head.zero_grad(); lo[0, cls].backward()
            A, G = acts["v"][0], grads["v"][0]
            cam = torch.relu((G.mean(dim=(1, 2))[:, None, None]*A).sum(0))
            cam = ((cam-cam.min())/(cam.max()-cam.min()+1e-8)).detach().numpy()
            h1.remove(); h2.remove()
            rgb = np.array(pil.resize((256, 256)))
            cam = cv2.resize(cam, (256, 256))
            heat = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
            ov = cv2.addWeighted(rgb[:, :, ::-1].copy(), 0.55, heat, 0.45, 0)
            ok = "OK" if cls == classes.index(c) else "MISS"
            cv2.putText(ov, f"{classes[cls][:14]} {prob*100:.0f}% {ok}", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(out, f"cam_{c}_{os.path.splitext(f)[0][:16]}.jpg"), ov)
            print(f"  {c:26s} pred={classes[cls]:20s} {ok}")
    print("\n-> ", out)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
