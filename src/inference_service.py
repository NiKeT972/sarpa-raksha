# -*- coding: utf-8 -*-
"""
Local inference microservice for the Sarpa Raksha demo (no external deps beyond what the
project already uses). Serves the two trained models over plain HTTP:
  - species : YOLOv11-cls species_v2  (models/yolo/species_v2/weights/best.pt)
  - venom   : EfficientNetV2-S backbone + trained head (models/venom_compare/effnet_head.pt)

POST /predict/species   body = raw image bytes  -> {name, confidence, top5:[{name,conf}]}
POST /predict/venom     body = raw image bytes  -> {label, confidence}
GET  /health            -> {status:"ok", models:[...]}
CORS enabled so the React dev server (localhost:3000) can call it directly.
Run:  python src/inference_service.py   (listens on 127.0.0.1:8000)
"""
import os, sys, io, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECIES_W = os.path.join(ROOT, "models", "yolo", "species_v2", "weights", "best.pt")
VENOM_HEAD = os.path.join(ROOT, "models", "venom_compare", "effnet_head.pt")
VENOM_CLASSES = ["NonVenomous", "Venomous"]

# venom-type / antivenom knowledge for the Big Four (drives the triage banner)
SPECIES_INFO = {
    "Indian_Cobra":       {"venom": "Venomous", "toxicity": "Neurotoxic + cytotoxic", "antivenom": "Polyvalent ASV"},
    "Common_Krait":       {"venom": "Venomous", "toxicity": "Neurotoxic",             "antivenom": "Polyvalent ASV"},
    "Russells_Viper":     {"venom": "Venomous", "toxicity": "Haemotoxic + nephrotoxic","antivenom": "Polyvalent ASV"},
    "Saw_Scaled_Viper":   {"venom": "Venomous", "toxicity": "Haemotoxic",             "antivenom": "Polyvalent ASV"},
    "Pit_Viper":          {"venom": "Venomous", "toxicity": "Local haemotoxic",       "antivenom": "Supportive; ASV if systemic"},
}
NONVENOM_DEFAULT = {"venom": "NonVenomous", "toxicity": "None / mild local", "antivenom": "Usually not required"}

print("loading models ...", flush=True)
import torch, torch.nn as nn
from torchvision import models as tvm, transforms
from PIL import Image
from ultralytics import YOLO

_species = YOLO(SPECIES_W)
_species_names = _species.names          # {idx: name}

_venom_net = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
_fd = _venom_net.classifier[1].in_features
_venom_net.classifier = nn.Identity(); _venom_net.eval()
for p in _venom_net.parameters(): p.requires_grad_(False)
_venom_head = nn.Linear(_fd, 2); _venom_head.load_state_dict(torch.load(VENOM_HEAD)); _venom_head.eval()
_PRE = transforms.Compose([transforms.Resize(232), transforms.CenterCrop(224), transforms.ToTensor(),
                           transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
_lock = threading.Lock()
print("models ready.", flush=True)

def pretty(name):
    return name.replace("_", " ")

def predict_species(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    with _lock:
        r = _species.predict(img, imgsz=224, verbose=False)[0]
    probs = r.probs
    top1 = int(probs.top1); conf = float(probs.top1conf)
    order = probs.data.argsort(descending=True).tolist()[:5]
    top5 = [{"name": pretty(_species_names[i]), "raw": _species_names[i],
             "conf": round(float(probs.data[i]), 3)} for i in order]
    raw = _species_names[top1]
    info = SPECIES_INFO.get(raw, NONVENOM_DEFAULT)
    return {"name": pretty(raw), "raw": raw, "confidence": round(conf, 3),
            "venom": info["venom"], "toxicity": info["toxicity"], "antivenom": info["antivenom"],
            "top5": top5}

def predict_venom(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = _PRE(img).unsqueeze(0)
    with _lock, torch.no_grad():
        logits = _venom_head(_venom_net(x))
        probs = logits.softmax(1)[0]
        idx = int(probs.argmax())
    return {"label": VENOM_CLASSES[idx], "confidence": round(float(probs[idx]), 3)}

class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code); self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "models": ["species:yolo11n-cls species_v2",
                                                   "venom:efficientnet_v2_s"]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            if self.path == "/predict/species":
                self._json(predict_species(data))
            elif self.path == "/predict/venom":
                self._json(predict_venom(data))
            else:
                self._json({"error": "unknown endpoint"}, 404)
        except Exception as e:
            self._json({"error": str(e)}, 500)

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"inference service on http://127.0.0.1:{port}  (species+venom)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
