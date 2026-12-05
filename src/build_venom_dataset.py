# -*- coding: utf-8 -*-
"""Build the supervised Venomous/NonVenomous bite dataset from:
  (1) human_venom_labels.csv  (student + medical practitioner labels on the archive bites)
  (2) data/bite_detection_yolo (65 pre-labeled real bite images, image-level label)
Stratified 70/15/15 split -> data/venom_bite/{train,val,test}/{Venomous,NonVenomous}
(ImageFolder layout, usable by YOLO-cls, torchvision, and the LBP+SVM script)."""
import os, csv, shutil, random, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = r"C:\Users\Annesha\Downloads\human_venom_labels.csv"
BITE_SRC = [os.path.join(ROOT, "data", "bite_classification", "train", "bite"),
            os.path.join(ROOT, "data", "bite_classification", "val", "bite")]
YOLO = os.path.join(ROOT, "data", "bite_detection_yolo")
OUT = os.path.join(ROOT, "data", "venom_bite")
CLASSES = ["NonVenomous", "Venomous"]
random.seed(42)

def find_bite(fname):
    for d in BITE_SRC:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None

def collect():
    items = []                       # (src_path, label_str, tag)
    # (1) human CSV labels
    n_csv = 0
    for r in csv.DictReader(open(CSV, encoding="utf-8")):
        lab = r["human_label"]
        if lab in CLASSES:
            p = find_bite(r["file"])
            if p:
                items.append((p, lab, "human")); n_csv += 1
    # (2) yolo detection image-level labels (Venomous if any box venomous)
    n_yolo = 0
    for split in ("train", "valid", "test"):
        idir = os.path.join(YOLO, split, "images"); ldir = os.path.join(YOLO, split, "labels")
        if not os.path.isdir(idir):
            continue
        for img in os.listdir(idir):
            stem = os.path.splitext(img)[0]
            lf = os.path.join(ldir, stem + ".txt")
            if not os.path.exists(lf):
                continue
            cls = [int(float(l.split()[0])) for l in open(lf) if l.strip()]
            if not cls:
                continue
            lab = "Venomous" if any(c == 1 for c in cls) else "NonVenomous"
            items.append((os.path.join(idir, img), lab, "yolo")); n_yolo += 1
    print(f"collected: {n_csv} human-labeled + {n_yolo} yolo-labeled = {len(items)}")
    return items

def main():
    items = collect()
    by_cls = collections.defaultdict(list)
    for p, lab, tag in items:
        by_cls[lab].append((p, tag))
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    counts = {s: collections.Counter() for s in ("train", "val", "test")}
    idx = 0
    for lab, lst in by_cls.items():
        random.shuffle(lst)
        n = len(lst); ntr = int(n * 0.70); nva = int(n * 0.15)
        parts = {"train": lst[:ntr], "val": lst[ntr:ntr+nva], "test": lst[ntr+nva:]}
        for split, group in parts.items():
            dst = os.path.join(OUT, split, lab); os.makedirs(dst, exist_ok=True)
            for p, tag in group:
                ext = os.path.splitext(p)[1].lower() or ".jpg"
                shutil.copy2(p, os.path.join(dst, f"{lab}_{tag}_{idx:04d}{ext}")); idx += 1
                counts[split][lab] += 1
    print("\nsplit  NonVenomous  Venomous  total")
    for s in ("train", "val", "test"):
        c = counts[s]
        print(f"{s:5s}  {c['NonVenomous']:11d}  {c['Venomous']:8d}  {c['NonVenomous']+c['Venomous']:5d}")
    print(f"\n-> {OUT}")

if __name__ == "__main__":
    main()
