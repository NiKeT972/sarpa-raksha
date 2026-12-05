# SnakeGuard AI — Dataset Inventory

Consolidated on 2026-08-06. Region focus: India (test locally: Mumbai / Raigad, coastal Maharashtra).
Originals preserved untouched in `data/raw_downloads/`.

## Folder map
```
data/
├── species_classification/   # PRIMARY species-ID + venom model  (2,927 imgs, 15 species, 80/20 split)
│   ├── train/  val/          # ImageFolder layout (one folder per species)
│   └── species_venom_map.csv # species -> venom_status + image counts
├── venom_binary/             # Binary venom classifier (1,776 imgs)
│   ├── Venomous/ (1,147)  NonVenomous/ (629)
├── bite_detection_yolo/      # CLEANED YOLO bite detector (65 imgs, 2 classes)
│   ├── train/ valid/ test/ (images+labels)  data.yaml
│   └── classes: 0=NonVenomous, 1=Venomous  (merged duplicate label from source)
├── bite_classification/      # NEW bite/no-bite image classifier (1,948 imgs, balanced 80/20)
│   ├── train/ val/  each with bite/ + no_bite/
│   └── bite=974 from archive_indian_snakes_more.zip; no_bite=974 sampled across Dermapp; smoke top1 0.97
├── archive_indian_snakes_more.zip  # RAW (62.6MB): 974 augmented snakebite-mark photos (mislabeled name)
├── negatives/
│   └── insect_bite_mark_yolo/ # 397 imgs (bed bug/fire ant/tick) — confounders, NOT snakebite
├── _needs_manual_review/
│   └── snakebite_detection_system_59class/ # 65 imgs / 59 noisy classes — cherry-pick Indian ones only
├── reference/
│   ├── maharashtra_snake_reference.csv      # species -> venom/severity/first-aid lookup (offline decision support)
│   └── body_location/                        # AZH body-location taxonomy + BodyMap region diagrams
└── raw_downloads/            # 10 original zips (Dermapp 11.4GB, snake sets, etc.)
docs/                         # systematic-review appendices + tropicalmed supplementary
models/  notebooks/           # (empty scaffolding)
```

## Dataset verdicts
| Set | Use | Quality |
|-----|-----|---------|
| species_classification | Snake species ID + venom status. **Primary asset.** Big Four + look-alikes, Indian. | ⭐ Strong |
| venom_binary | Augment/standalone venom-vs-nonvenom classifier | ✅ Good (⚠️ Google-scraped, copyright caveat) |
| bite_detection_yolo | Detect/annotate bite mark on skin (venom hint) | 🟡 Clean but TINY (65) — needs more data |
| negatives/insect_bite | Teach model "not a snakebite" | ✅ Useful as negatives |
| _needs_manual_review | Salvage a few Indian cobra/bite images | ❌ Mostly noise (non-Indian + junk classes) |
| reference/* | Offline lookup + questionnaire location schema | ✅ Reference only |
| docs/* | Literature review / methods section | 📄 No training value |

## Known gaps (still to source)
1. **Real Indian snakebite CASE tabular data** (bite site + time + symptoms -> species/severity). Best lead: ICMR snakebite study portal (access-restricted — mentor to request). Interim: synthetic CSV (see `data/tabular/`).
2. **Bounding-box labels for bite-mark DETECTOR** — the 974 new images are image-level only (great for the classifier); annotate boxes to grow the detector beyond 65.
3. **De-duplicated / higher-res bite photos** — the 974 are augmented + some watermarked; source clean originals before shipping.

## Dataset licensing note
- species_classification (archive.zip source): Kaggle-sourced Indian snake images — verify redistribution terms before shipping.
- venom_binary (Indian-Snakes-Dataset, MIT license): README states images scraped from Google — **research use; re-verify for deployment.**
- bite_detection_yolo: Roboflow, CC BY 4.0 (attribute).
- Treat `maharashtra_snake_reference.csv` as a triage aid — clinician-validate before any app release.
