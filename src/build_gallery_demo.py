"""
Top-5 Suggestion Gallery demo — SnakeGuard AI
The "snake escaped, no photo" path: from the user's description + location + time, the tabular
model ranks the likely species, we show the top-5 with REAL iNaturalist photos, and tapping one
runs the REAL fusion decision (venom -> antivenom -> rescue). Outputs a self-contained clickable
HTML page (images embedded, CC attributions + disclaimer included).

Usage:  python src/build_gallery_demo.py
Output: demos/suggestion_gallery_demo.html
"""
import os, sys, csv, base64, io, json, joblib
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion  # reuse fuse() + antivenom logic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB  = os.path.join(ROOT, "models", "tabular", "tabular_likely_species.joblib")
INAT = os.path.join(ROOT, "data", "inaturalist_maharashtra")
WEB  = os.path.join(ROOT, "data", "species_classification", "train")
OUT  = os.path.join(ROOT, "demos"); os.makedirs(OUT, exist_ok=True)

CLASS_TO_INAT = {
    "Indian_Cobra":"Indian_Cobra","Common_Krait":"Common_Krait","Russells_Viper":"Russells_Viper",
    "Saw_Scaled_Viper":"Saw_Scaled_Viper","Pit_Viper":"Bamboo_Pit_Viper","Indian_Rat_Snake":"Indian_Rat_Snake",
    "Common_Wolf_Snake":"Common_Wolf_Snake","Keelback":"Checkered_Keelback","Indian_Python":"Indian_Rock_Python",
    "Indian_Sand_Boa":"Common_Sand_Boa","Common_Trinket":"Common_Trinket","Racer_Snake":"Banded_Racer",
    "Indian_Cat_Snake":"Common_Cat_Snake","Kukri_Snake":"Common_Kukri",
}
PRETTY = {"Indian_Cobra":"Indian Cobra","Common_Krait":"Common Krait","Russells_Viper":"Russell's Viper",
          "Saw_Scaled_Viper":"Saw-scaled Viper","Pit_Viper":"Bamboo Pit Viper","Indian_Rat_Snake":"Indian Rat Snake",
          "Common_Wolf_Snake":"Common Wolf Snake","Keelback":"Checkered Keelback","Indian_Python":"Indian Rock Python",
          "Indian_Sand_Boa":"Sand Boa","Common_Trinket":"Common Trinket","Racer_Snake":"Racer Snake",
          "Indian_Cat_Snake":"Cat Snake","Kukri_Snake":"Kukri Snake","Black_Headed_Royal_Snake":"Black-headed Royal Snake"}

# ---- attribution lookup (CC-BY compliance) ----
ATTR = {}
apath = os.path.join(INAT, "ATTRIBUTIONS.csv")
if os.path.exists(apath):
    for r in csv.DictReader(open(apath, encoding="utf-8")):
        ATTR[r["filename"]] = r.get("attribution","")

def rep_image(cls):
    """Return (data_uri, credit) for a representative photo of a class."""
    folder = CLASS_TO_INAT.get(cls)
    src = None; credit = ""
    if folder:
        d = os.path.join(INAT, folder)
        if os.path.isdir(d):
            files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg",".jpeg",".png")))
            if files:
                src = os.path.join(d, files[0]); credit = ATTR.get(files[0], "iNaturalist (CC)")
    if src is None:  # fallback to web training image
        d = os.path.join(WEB, cls)
        if os.path.isdir(d):
            files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg",".jpeg",".png")))
            if files: src = os.path.join(d, files[0]); credit = "training set image"
    if src is None: return "", ""
    im = Image.open(src).convert("RGB"); im.thumbnail((420, 420))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), credit

# ---- the no-photo scenario (snake escaped; user describes context) ----
scenario = dict(bite_body_site="Foot_Ankle", time_of_day="Night", month="Jul", season="Monsoon",
                district="Raigad", activity="Sleeping", minutes_since_bite=40,
                local_pain="None", swelling="None", bleeding_gums_or_wound="No",
                ptosis_droopy_eyes="Yes", breathing_difficulty="Yes", fang_marks="None",
                snake_seen="No", snake_pattern_reported="Not_Seen")
SCEN_TEXT = ("No snake photo (it escaped). Night-time bite on the foot while sleeping, "
             "Raigad, monsoon. No local pain or swelling, but drooping eyelids and "
             "difficulty breathing have started.")

# intrinsic venom nature per species (for the card badge + antivenom)
VENOM = {"Indian_Cobra":"Highly Venomous","Common_Krait":"Highly Venomous",
         "Russells_Viper":"Highly Venomous","Saw_Scaled_Viper":"Highly Venomous",
         "Pit_Viper":"Venomous","Indian_Cat_Snake":"Mildly Venomous",
         "Indian_Rat_Snake":"Non-venomous","Common_Wolf_Snake":"Non-venomous","Keelback":"Non-venomous",
         "Indian_Python":"Non-venomous","Indian_Sand_Boa":"Non-venomous","Common_Trinket":"Non-venomous",
         "Racer_Snake":"Non-venomous","Kukri_Snake":"Non-venomous","Black_Headed_Royal_Snake":"Non-venomous"}
SEV_ORD = ["None","Mild","Moderate","Severe","Critical"]

# ---- rank species with the tabular model, take top-5 ----
clf = joblib.load(TAB)
proba = clf.predict_proba(pd.DataFrame([scenario]))[0]
order = sorted(zip(clf.classes_, proba), key=lambda t: -t[1])[:5]

# severity is symptom-driven -> the same regardless of which species the user picks (fail-safe)
severity, _ = fusion._predict("severity", scenario)
emergency = SEV_ORD.index(severity) >= SEV_ORD.index("Moderate")

cards = []
for cls, p in order:
    img, credit = rep_image(cls)
    venom = VENOM.get(cls, "Non-venomous")
    non_ven = (venom == "Non-venomous")
    antivenom = fusion.antivenom_for(cls, "NonVenomous" if non_ven else "Venomous")
    # safety flag: user picked a non-venomous snake, but symptoms look like envenomation
    mismatch = non_ven and SEV_ORD.index(severity) >= SEV_ORD.index("Severe")
    cards.append({
        "cls": cls, "name": PRETTY.get(cls, cls), "match": round(100*float(p)),
        "img": img, "credit": credit, "venom": venom, "severity": severity,
        "antivenom": antivenom, "alert": (emergency or not non_ven), "mismatch": mismatch,
    })

# ---- render self-contained HTML ----
VBADGE = {"Venomous":"#c0392b","Highly Venomous":"#c0392b","Mildly Venomous":"#e67e22",
          "MildlyVenomous":"#e67e22","DryBite":"#e67e22","Non-venomous":"#27ae60",
          "NonVenomous":"#27ae60","None":"#27ae60"}
def badge(v): return VBADGE.get(v, "#7f8c8d")

cards_html = ""
for i, c in enumerate(cards):
    cards_html += f"""
    <div class="card" onclick="pick({i})">
      <img src="{c['img']}" alt="{c['name']}"/>
      <div class="cardbody">
        <div class="cname">{c['name']}</div>
        <span class="vb" style="background:{badge(c['venom'])}">{c['venom']}</span>
        <div class="match">description match&nbsp;·&nbsp;<b>{c['match']}%</b></div>
      </div>
    </div>"""

DEC = json.dumps(cards)
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SnakeGuard AI — Suggestion Gallery</title>
<style>
:root{{--bg:#0f1720;--card:#18232f;--ink:#e8eef4;--mut:#9fb0c0;--acc:#3aa0ff;--line:#243444}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);
font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.5}}
.wrap{{max-width:920px;margin:0 auto;padding:22px}}
h1{{font-size:1.35rem;margin:0 0 2px}} .sub{{color:var(--mut);font-size:.9rem;margin-bottom:18px}}
.scn{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:16px}}
.scn .lab{{color:var(--acc);font-size:.72rem;letter-spacing:.08em;text-transform:uppercase}}
.ask{{font-weight:600;margin:6px 0 12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;
cursor:pointer;transition:transform .12s,border-color .12s}}
.card:hover{{transform:translateY(-3px);border-color:var(--acc)}}
.card img{{width:100%;height:120px;object-fit:cover;display:block;background:#222}}
.cardbody{{padding:9px 10px}} .cname{{font-weight:600;font-size:.9rem}}
.vb{{display:inline-block;color:#fff;font-size:.66rem;padding:2px 7px;border-radius:20px;margin:5px 0}}
.match{{color:var(--mut);font-size:.74rem}}
#result{{display:none;margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}}
#result h2{{margin:0 0 4px;font-size:1.1rem}} .row{{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}}
.pill{{padding:6px 11px;border-radius:8px;font-size:.82rem;border:1px solid var(--line)}}
.emg{{background:#3a1414;border-color:#c0392b;color:#ffb4a8;font-weight:600}}
.av{{background:#10202e;border-color:#295;color:#bfe;font-size:.86rem;padding:10px 12px;border-radius:8px;margin-top:8px}}
.foot{{color:var(--mut);font-size:.72rem;margin-top:22px;border-top:1px solid var(--line);padding-top:12px}}
.credit{{color:var(--mut);font-size:.62rem;padding:0 10px 8px}}
</style></head><body><div class="wrap">
<h1>🐍 SnakeGuard AI — Species Suggestion Gallery</h1>
<div class="sub">Prototype · the "snake escaped, no photo" path · demo scenario</div>
<div class="scn"><div class="lab">What the user told us</div>
<div>{SCEN_TEXT}</div></div>
<div class="ask">Based on your description, location & time, here are the 5 closest matches —
tap the one that looks like the snake you saw:</div>
<div class="grid">{cards_html}</div>
<div class="credit">Photos: iNaturalist contributors (Creative Commons). Tap a card for details.</div>
<div id="result"></div>
<div class="foot"><b>Prototype — not medical advice.</b> Species ranking from the questionnaire model
(description + geolocation + time of day + season). Severity is symptom-driven (fail-safe), so rescue
triggers regardless of species. Snake photos © their respective iNaturalist photographers under
Creative Commons; full attributions in data/inaturalist_maharashtra/ATTRIBUTIONS.csv.</div>
</div>
<script>
const D = {DEC};
function pick(i){{
  const c = D[i];
  const emg = c.alert;
  document.getElementById('result').style.display='block';
  const vcol = {{"Highly Venomous":"#c0392b","Venomous":"#c0392b","Mildly Venomous":"#e67e22","Non-venomous":"#27ae60"}}[c.venom]||"#789";
  document.getElementById('result').innerHTML =
    '<h2>Confirmed: '+c.name+'</h2>'+
    '<div class="row">'+
      '<span class="pill" style="border-color:'+vcol+'">Venom: <b>'+c.venom+'</b></span>'+
      '<span class="pill">Severity: <b>'+c.severity+'</b></span>'+
    '</div>'+
    (c.mismatch ? '<div class="av" style="background:#3a2a10;border-color:#e67e22;color:#ffd9a8">'+
      '⚠️ Your symptoms suggest possible envenomation, but this species is non-venomous. '+
      'If you are unsure of the identification, treat this as an emergency and seek antivenom care.</div>' : '')+
    '<div class="av">💉 '+c.antivenom+'</div>'+
    (emg ? '<div class="row"><span class="pill emg">🚨 Alert nearest hospital</span>'+
           '<span class="pill emg">📞 Ambulance speed-dial enabled</span></div>' :
           '<div class="row"><span class="pill">Observe & confirm species; seek care if symptoms develop</span></div>')+
    '<div class="credit" style="padding-left:0">Photo: '+ (c.credit||'') +'</div>';
  document.getElementById('result').scrollIntoView({{behavior:'smooth',block:'nearest'}});
}}
</script></body></html>"""

path = os.path.join(OUT, "suggestion_gallery_demo.html")
open(path, "w", encoding="utf-8").write(html)
print("Top-5 ranked for the no-photo scenario:")
for c in cards: print(f"  {c['match']:3d}%  {c['name']:20s}  venom={c['venom']}")
print(f"\nWrote -> {path}  ({os.path.getsize(path)//1024} KB)")
