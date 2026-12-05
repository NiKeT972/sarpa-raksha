# SnakeGuard AI — pipeline (src/)

Three models feed one fusion decision. Mirrors the app flow: capture photo(s) + answer questionnaire → triage.

```
 snake photo ─► train_species.py  (YOLO-cls)   ─► species ─────► antivenom
 bite photo  ─► train_bite.py     (YOLO-detect) ─► venom + location ─┐
 questionnaire ► train_tabular.py (sklearn RF)  ─► species/venom/severity
                                                                     │
                                          fusion.py ◄────────────────┘
                                          • species: photo if confident, else questionnaire appearance
                                          • venom  : fail-safe OR
                                          • severity: fail-safe MAX  → hospital alert + ambulance speed-dial
```

## Run order
```bash
python src/train_tabular.py                 # fast (seconds) — saves models/tabular/*.joblib
python src/train_species.py --epochs 30 --imgsz 224   # snake ID (GPU recommended)
python src/train_bite.py   --epochs 50 --imgsz 416     # bite mark (needs more data first)
python src/fusion.py                        # demo: 3 scenarios end-to-end
```
Short defaults in the train scripts are **smoke-test** sizes to prove it runs on CPU. Raise epochs/imgsz for real training.

## Current status (2026-08-06 proof run)
| Model | Data | Result |
|-------|------|--------|
| tabular severity | 1,500 synthetic | acc **0.93** |
| tabular venom | " | acc **0.87** |
| tabular species | " | acc **0.60** (questionnaire alone — photo model boosts this) |
| species-cls | 2,927 imgs / 15 cls | 3-epoch/96px CPU smoke: **top1 0.51, top5 0.85** (climbing — raise epochs for real acc) |
| bite-detect | 65 imgs / 2 cls | runs; **mAP50 ≈ 0.06** — code OK, **data-starved, collect more** |
| bite-cls (bite/no-bite) | 1,948 imgs / 2 cls | 5-epoch/128px smoke: **top1 0.97** (⚠️ augmentation leakage — optimistic) |

## Model responsibilities (per project design)
- **Bite mark** = where/how the bite is + venomous? + severity → medical-emergency trigger.
- **Snake photo** = which species → which antivenom.
- **Questionnaire** = fallback snake appearance when no photo + symptoms for severity.
- **Fusion** = confidence-weighted; **never under-triage** (severity = worst across sources; venomous ⇒ ≥ Moderate).

## Deployment notes (targets from proposal)
- Export for mobile: `YOLO(...).export(format="tflite")` (Android) / `format="coreml"` (iOS); tabular RF → ONNX or a tiny rule table.
- Offline: bundle quantized weights + `reference/maharashtra_snake_reference.csv` + a local hospital table.
- Latency budget <100ms (max 150): use `yolo11n` size, imgsz ≤ 320, INT8 quantization.
- ⚠️ Synthetic tabular data + tiny bite set — validate on real data before any clinical claim.
```
