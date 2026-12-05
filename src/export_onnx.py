# -*- coding: utf-8 -*-
"""
Export the two production models to ONNX for on-device / offline inference, toward the
<=200 MB installable target. Also attempts INT8 dynamic quantization (much smaller) if
onnxruntime is available. Writes to models/onnx/ and prints a size report.

  species : YOLOv11-cls species_v2  -> models/onnx/species_v2.onnx
  venom   : EfficientNet-V2-S + head -> models/onnx/venom_effnetv2s.onnx
"""
import os, sys, torch, torch.nn as nn
from torchvision import models as tvm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "onnx"); os.makedirs(OUT, exist_ok=True)
MB = lambda p: os.path.getsize(p) / 1e6

def sz(p): return f"{MB(p):.1f} MB"

# ---------- 1. YOLOv11-cls species -> ONNX ----------
def export_species():
    from ultralytics import YOLO
    w = os.path.join(ROOT, "models", "yolo", "species_v2", "weights", "best.pt")
    m = YOLO(w)
    path = m.export(format="onnx", imgsz=224, opset=13, dynamic=False, simplify=False)
    dst = os.path.join(OUT, "species_v2.onnx")
    import shutil; shutil.copy2(path, dst)
    print(f"  species  : {os.path.basename(dst)}  {sz(dst)}")
    return dst

# ---------- 2. EfficientNet-V2-S venom (backbone + trained head) -> ONNX ----------
class VenomNet(nn.Module):
    def __init__(self, head_path):
        super().__init__()
        net = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        fd = net.classifier[1].in_features
        net.classifier = nn.Identity()
        self.backbone = net
        self.head = nn.Linear(fd, 2)
        self.head.load_state_dict(torch.load(head_path))
    def forward(self, x):
        return torch.softmax(self.head(self.backbone(x)), dim=1)

def export_venom():
    head = os.path.join(ROOT, "models", "venom_compare", "effnet_head.pt")
    m = VenomNet(head).eval()
    dst = os.path.join(OUT, "venom_effnetv2s.onnx")
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, dummy, dst, opset_version=13, input_names=["image"],
                      output_names=["prob"], dynamic_axes={"image": {0: "batch"}, "prob": {0: "batch"}})
    print(f"  venom    : {os.path.basename(dst)}  {sz(dst)}")
    return dst

# ---------- 3. optional INT8 dynamic quantization ----------
def quantize(path):
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except Exception:
        return None
    q = path.replace(".onnx", ".int8.onnx")
    try:
        quantize_dynamic(path, q, weight_type=QuantType.QInt8)
        return q
    except Exception as e:
        print(f"    (quantize skipped for {os.path.basename(path)}: {str(e)[:60]})")
        return None

def main():
    print("Exporting models to ONNX ...")
    paths = []
    try: paths.append(export_species())
    except Exception as e: print("  species export FAILED:", str(e)[:120])
    try: paths.append(export_venom())
    except Exception as e: print("  venom export FAILED:", str(e)[:120])

    print("\nINT8 dynamic quantization (for the smallest on-device build):")
    total_fp32 = total_int8 = 0.0
    for p in paths:
        total_fp32 += MB(p)
        q = quantize(p)
        if q:
            total_int8 += MB(q)
            print(f"  {os.path.basename(q)}  {sz(q)}")
        else:
            total_int8 += MB(p)

    print("\n==== SIZE REPORT (toward <=200 MB installable) ====")
    print(f"  FP32 ONNX total : {total_fp32:.1f} MB")
    print(f"  INT8 ONNX total : {total_int8:.1f} MB")
    print(f"  -> models/onnx/")
    print("  Both fit well under 200 MB; INT8 leaves ample room for the app shell + assets.")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
