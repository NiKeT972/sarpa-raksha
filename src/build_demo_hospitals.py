# -*- coding: utf-8 -*-
"""Build the DEMO hospital dataset for the Sarpa Raksha dispatch demo (Nashik district,
Maharashtra). Source names/districts/tiers come from the real directory CSV; coordinates,
antivenom stock, ambulance readiness and phone numbers are SYNTHESISED for the demo only
(clearly flagged) because the directory has no geo/stock/ambulance fields and Google APIs
are not yet linked. Writes app/sarpa-raksha/backend/data/sarpa-hospitals.json."""
import os, csv, json, random, math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "hospital_directory", "Maharashtra.csv")
OUT = os.path.join(ROOT, "app", "sarpa-raksha", "backend", "data", "sarpa-hospitals.json")
DISTRICT = "Nashik"
NASHIK = (19.9975, 73.7898)     # district centre anchor (matches app's existing demo coords)
random.seed(7)

def slug(s):
    return "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")[:40]

def jitter(center, km_spread=28):
    # spread hospitals within ~km_spread km of the anchor
    dlat = (random.uniform(-1, 1) * km_spread) / 111.0
    dlng = (random.uniform(-1, 1) * km_spread) / (111.0 * math.cos(math.radians(center[0])))
    return round(center[0] + dlat, 5), round(center[1] + dlng, 5)

def main():
    rows = list(csv.reader(open(CSV, encoding="utf-8", errors="replace")))[1:]
    nashik = [r for r in rows if r[1].strip() == DISTRICT]
    out = []
    for i, r in enumerate(nashik):
        name, district, tier, ftype = r[0].strip(), r[1].strip(), r[2].strip(), r[3].strip()
        lat, lng = jitter(NASHIK)
        # demo stock: ~65% Stocked, 22% Low, 13% Out; higher-tier more likely stocked
        rstock = random.random()
        higher = "Tier 1" in tier or "District" in tier or "Government" in ftype
        stock = ("Stocked" if rstock < (0.60 if higher else 0.42)
                 else "Low" if rstock < (0.82 if higher else 0.70) else "Out")
        ambulance = random.random() < (0.68 if higher else 0.45)
        out.append({
            "id": f"{slug(name)}-{i}",
            "name": name,
            "area": district,
            "district": district,
            "state": "Maharashtra",
            "tier": tier,
            "type": ftype,
            "latitude": lat,
            "longitude": lng,
            "antivenomStock": stock,          # Stocked | Low | Out
            "ambulanceReady": ambulance,      # bool
            "phone": "+91 00000 00000",   # placeholder: never publish random real-looking numbers
            "lastConfirmed": "Demo data (synthesised)",
            "demo": True
        })
    # guarantee at least a few clearly-eligible hospitals near the victim for a clean demo
    for h in out[:4]:
        h["antivenomStock"] = "Stocked"; h["ambulanceReady"] = True
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    n_elig = sum(1 for h in out if h["antivenomStock"] != "Out" and h["ambulanceReady"])
    print(f"wrote {len(out)} Nashik hospitals -> {OUT}")
    print(f"  eligible (stock!=Out AND ambulanceReady): {n_elig}")
    print(f"  stock: " + ", ".join(f"{s}={sum(1 for h in out if h['antivenomStock']==s)}"
                                   for s in ('Stocked','Low','Out')))

if __name__ == "__main__":
    main()
