"""
iNaturalist Maharashtra snake-photo fetcher — SnakeGuard AI
Downloads openly-licensed (Creative Commons) research-grade wild snake photos observed in
Maharashtra (iNat place_id 6683), for the medically-important species + common look-alikes.

- License filter: cc0, cc-by, cc-by-nc, cc-by-sa, cc-by-nc-sa  (ND excluded — no-derivatives).
- 1 photo per observation (diversity), capped at --target per species.
- Saves to data/inaturalist_maharashtra/<Species>/ and logs FULL attribution to ATTRIBUTIONS.csv
  (required by CC-BY). Kept SEPARATE from the training set so you can review before merging.

Usage:  python src/fetch_inaturalist_maharashtra.py --target 120
"""
import os, csv, json, time, glob, argparse, urllib.request, urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "data", "inaturalist_maharashtra")
PLACE_ID = 6683  # Maharashtra (admin_level 10)
LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
UA = {"User-Agent": "SnakeGuard-academic-capstone/1.0 (non-commercial student research)"}

# folder_name -> iNat scientific name (Maharashtra-relevant, aligned to our 15 classes)
SPECIES = {
    "Indian_Cobra":        "Naja naja",
    "Common_Krait":        "Bungarus caeruleus",
    "Russells_Viper":      "Daboia russelii",
    "Saw_Scaled_Viper":    "Echis carinatus",
    "Bamboo_Pit_Viper":    "Craspedocephalus gramineus",
    "Indian_Rat_Snake":    "Ptyas mucosa",
    "Common_Wolf_Snake":   "Lycodon aulicus",
    "Checkered_Keelback":  "Fowlea piscator",
    "Indian_Rock_Python":  "Python molurus",
    "Common_Sand_Boa":     "Eryx conicus",
    "Common_Trinket":      "Coelognathus helena",
    "Banded_Racer":        "Argyrogena fasciolata",
    "Common_Cat_Snake":    "Boiga trigonata",
    "Common_Kukri":        "Oligodon arnensis",
}

def api(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.load(r)

def download(url, path):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r, open(path, "wb") as f:
        f.write(r.read())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300, help="max photos per species")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    attr_path = os.path.join(OUT, "ATTRIBUTIONS.csv")
    new_file = not os.path.exists(attr_path)
    af = open(attr_path, "a", newline="", encoding="utf-8")
    aw = csv.writer(af)
    if new_file:
        aw.writerow(["species_folder","scientific_name","filename","photo_id","observation_id",
                     "license","attribution","observation_url"])

    summary = {}
    for folder, sci in SPECIES.items():
        d = os.path.join(OUT, folder); os.makedirs(d, exist_ok=True)
        got = 0; new = 0; seen = set(); total = 0; page = 1
        while got < args.target:
            try:
                q = urllib.parse.urlencode({
                    "place_id": PLACE_ID, "taxon_name": sci, "quality_grade": "research",
                    "photo_license": LICENSES, "per_page": 200, "page": page,
                    "order_by": "votes", "order": "desc"})
                data = api(f"https://api.inaturalist.org/v1/observations?{q}")
            except Exception as e:
                print(f"[{folder}] API error p{page}: {e}"); break
            total = data.get("total_results", 0)
            results = data.get("results", [])
            if not results: break                # no more pages
            for o in results:
                if got >= args.target: break
                photos = o.get("photos") or []
                if not photos: continue
                ph = photos[0]                   # 1 photo/observation for diversity
                pid = ph.get("id")
                if pid in seen: continue
                seen.add(pid)
                lic = ph.get("license_code") or ""
                if not lic or lic == "null": continue      # skip anything not CC-tagged
                # idempotent top-up: if already downloaded, count it and skip (no re-download, no dup CSV row)
                if glob.glob(os.path.join(d, f"{folder}_{pid}.*")):
                    got += 1; continue
                url = (ph.get("url") or "").replace("square", "medium")
                if not url: continue
                ext = os.path.splitext(url.split("?")[0])[1] or ".jpg"
                try:
                    download(url, os.path.join(d, f"{folder}_{pid}{ext}"))
                except Exception as e:
                    print(f"  [{folder}] download fail {pid}: {e}"); continue
                aw.writerow([folder, sci, f"{folder}_{pid}{ext}", pid, o.get("id"), lic,
                             ph.get("attribution",""), f"https://www.inaturalist.org/observations/{o.get('id')}"])
                got += 1; new += 1
                time.sleep(0.3)   # be polite to the S3 host
            if len(results) < 200: break         # last page reached
            page += 1
            time.sleep(1.0)
        summary[folder] = got
        print(f"[{folder:20s}] {sci:28s} available={total:4d}  total={got}  new={new}")
        af.flush()
        time.sleep(1.0)       # be polite to the API between species

    af.close()
    print("\n==== SUMMARY (downloaded / species) ====")
    for k, v in summary.items(): print(f"  {k:20s} {v}")
    print(f"TOTAL: {sum(summary.values())} images -> {OUT}")
    print("Attributions logged -> ATTRIBUTIONS.csv (keep for CC-BY compliance)")

if __name__ == "__main__":
    main()
