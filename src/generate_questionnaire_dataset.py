"""
SnakeGuard AI - Synthetic snakebite questionnaire dataset generator
===================================================================
Produces a tabular CSV for the app's questionnaire model (symptoms + context -> species/venom/severity/action).

*** THIS DATA IS SYNTHETIC ***
It is calibrated to published Indian snakebite epidemiology so the tabular pipeline can be
built and tested TODAY, while real clinical data (e.g. ICMR portal / partner hospital) is sourced.
Distributions used (approx, from Indian clinico-epidemiological studies):
  - Lower-limb bites ~71%, upper-limb ~22%, trunk/other ~7%
  - Monsoon (Jun-Sep) peak ~69% of cases; evening/night bias
  - Krait: nocturnal, bites during sleep, minimal local signs, delayed neurotoxicity
  - Viper (Russell's/saw-scaled): hemotoxic -> local swelling + bleeding + AKI
  - Cobra: neurotoxic/cytotoxic -> severe local + possible ptosis/respiratory
  - ~30% of venomous bites are "dry" (no envenomation)
Labels are consistent with data/reference/maharashtra_snake_reference.csv and species_venom_map.csv.
"""
import csv, random, os

random.seed(42)
N = 1500
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tabular")   # <root>/data/tabular
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "snakebite_questionnaire_synthetic.csv")

def pick(d):
    return random.choices(list(d.keys()), weights=list(d.values()))[0]

# --- ground-truth species prevalence (presenting bites, Maharashtra-weighted) ---
SPECIES = {
    "Russells_Viper":        (0.16, "Venomous",       "Hemotoxic_Cytotoxic"),
    "Indian_Cobra":          (0.14, "Venomous",       "Neurotoxic_Cytotoxic"),
    "Common_Krait":          (0.10, "Venomous",       "Neurotoxic"),
    "Saw_Scaled_Viper":      (0.08, "Venomous",       "Hemotoxic"),
    "Pit_Viper":             (0.03, "Venomous",       "Hemotoxic"),
    "Indian_Rat_Snake":      (0.16, "NonVenomous",    "None"),
    "Common_Wolf_Snake":     (0.07, "NonVenomous",    "None"),
    "Keelback":              (0.05, "NonVenomous",    "None"),
    "Racer_Snake":           (0.05, "NonVenomous",    "None"),
    "Indian_Python":         (0.04, "NonVenomous",    "None"),
    "Indian_Sand_Boa":       (0.03, "NonVenomous",    "None"),
    "Kukri_Snake":           (0.03, "NonVenomous",    "None"),
    "Indian_Cat_Snake":      (0.02, "MildlyVenomous", "Mild_Local"),
    "Common_Trinket":        (0.02, "NonVenomous",    "None"),
    "Black_Headed_Royal_Snake":(0.02,"NonVenomous",   "None"),
}
sp_names = list(SPECIES.keys())
sp_wts = [SPECIES[s][0] for s in sp_names]

BODY_SITES = {  # aligned to BodyMap regions
    "Foot_Ankle":0.40, "Lower_Leg":0.23, "Thigh":0.08,
    "Hand_Fingers":0.13, "Forearm":0.06, "Upper_Arm":0.03,
    "Trunk_Back":0.04, "Buttock":0.02, "Head_Neck":0.01,
}
MONTHS = {  # monsoon peak
    "Jan":0.03,"Feb":0.03,"Mar":0.04,"Apr":0.05,"May":0.06,"Jun":0.12,
    "Jul":0.16,"Aug":0.17,"Sep":0.13,"Oct":0.09,"Nov":0.06,"Dec":0.06,
}
def season_of(m):
    return "Monsoon" if m in ("Jun","Jul","Aug","Sep") else ("Summer" if m in ("Mar","Apr","May") else "Winter_PostMonsoon")
DISTRICTS = {"Raigad":0.30,"Mumbai_Suburban":0.22,"Thane":0.20,"Palghar":0.15,"Ratnagiri":0.13}

PATTERN = {  # visual pattern the victim/bystander reports, by species
    "Russells_Viper":"Chain_Oval_Spots","Saw_Scaled_Viper":"Wavy_Lines_Serrated",
    "Pit_Viper":"Triangular_Head_Green","Indian_Cobra":"Hood_Spectacle_Mark",
    "Common_Krait":"Paired_White_Bands","Indian_Rat_Snake":"Plain_Long_Body",
    "Common_Wolf_Snake":"Irregular_White_Bands","Keelback":"Checkered_Body",
    "Racer_Snake":"Plain_Long_Body","Indian_Python":"Large_Blotches",
    "Indian_Sand_Boa":"Thick_Blunt_Body","Kukri_Snake":"Plain_Body",
    "Indian_Cat_Snake":"Vertical_Bars","Common_Trinket":"Plain_Body",
    "Black_Headed_Royal_Snake":"Black_Head_Plain",
}

def y(p): return "Yes" if random.random() < p else "No"

rows = []
for i in range(N):
    sp = random.choices(sp_names, weights=sp_wts)[0]
    _, venom, vtype = SPECIES[sp]

    # dry bite for venomous (~30%) / mildly venomous (~50%)
    dry = False
    if venom == "Venomous" and random.random() < 0.30: dry = True
    if venom == "MildlyVenomous" and random.random() < 0.50: dry = True
    envenomed = (venom in ("Venomous","MildlyVenomous")) and not dry

    # --- context features (some species-conditioned) ---
    if sp == "Common_Krait":
        tod = pick({"Night":0.70,"Evening":0.18,"Morning":0.08,"Afternoon":0.04})
        act = pick({"Sleeping":0.60,"Household":0.20,"Walking":0.12,"Farming_Field":0.08})
    else:
        tod = pick({"Morning":0.22,"Afternoon":0.20,"Evening":0.33,"Night":0.25})
        act = pick({"Farming_Field":0.38,"Walking":0.30,"Household":0.18,"Sleeping":0.06,"Handling_Snake":0.08})
    site = pick(BODY_SITES)
    if act == "Sleeping":  # sleeping bites more often trunk/hand
        site = pick({"Hand_Fingers":0.30,"Trunk_Back":0.22,"Foot_Ankle":0.20,"Forearm":0.14,"Lower_Leg":0.14})
    month = pick(MONTHS); season = season_of(month); district = pick(DISTRICTS)
    mins = int(random.choices([15,45,90,180,360,720],weights=[0.15,0.25,0.25,0.18,0.12,0.05])[0]*random.uniform(0.6,1.4))
    early = mins < 30  # systemic signs may not have developed yet

    # --- symptom generation ---
    if not envenomed:  # non-venomous OR dry bite
        local_pain = pick({"None":0.45,"Mild":0.45,"Severe":0.10})
        swelling   = pick({"None":0.60,"Mild":0.35,"Severe":0.05})
        bleeding=ptosis=breath = "No"
        fang = pick({"Rows":0.30,"Single":0.30,"Pair":0.15,"None":0.25})
    elif vtype.startswith("Neurotoxic") and sp=="Common_Krait":
        local_pain = pick({"None":0.55,"Mild":0.35,"Severe":0.10})
        swelling   = pick({"None":0.65,"Mild":0.30,"Severe":0.05})
        bleeding   = "No"
        ptosis     = "No" if early else y(0.75)
        breath     = "No" if early else y(0.55)
        fang       = pick({"None":0.40,"Single":0.30,"Pair":0.30})
    elif "Neurotoxic" in vtype:  # cobra
        local_pain = pick({"Mild":0.30,"Severe":0.70})
        swelling   = pick({"Mild":0.35,"Severe":0.65})
        bleeding   = "No"
        ptosis     = "No" if early else y(0.55)
        breath     = "No" if early else y(0.40)
        fang       = pick({"Pair":0.70,"Single":0.20,"Rows":0.10})
    else:  # hemotoxic vipers
        local_pain = pick({"Mild":0.20,"Severe":0.80})
        swelling   = pick({"Mild":0.20,"Severe":0.80})
        bleeding   = "No" if early else y(0.70)
        ptosis     = "No"
        breath     = "No"
        fang       = pick({"Pair":0.75,"Single":0.20,"Rows":0.05})

    # --- snake seen / pattern reported ---
    seen = y(0.20 if (tod=="Night" or act=="Sleeping") else 0.55)
    pattern = PATTERN[sp] if seen=="Yes" else "Not_Seen"

    # --- severity ---
    if not envenomed:
        severity = "None" if (local_pain=="None" and swelling=="None") else "Mild"
    else:
        severity = "Moderate"
        if breath=="Yes" or ptosis=="Yes": severity = "Critical" if breath=="Yes" else "Severe"
        if bleeding=="Yes" and swelling=="Severe": severity = "Severe"
        if sp=="Common_Krait" and (ptosis=="Yes" or breath=="Yes"): severity="Critical"
    if sp=="Indian_Cat_Snake" and envenomed: severity="Mild"

    # --- recommended action ---
    if severity in ("Severe","Critical"):
        action = "EMERGENCY: call ambulance, immobilize limb, nearest ASV/ICU now, monitor breathing"
    elif severity == "Moderate":
        action = "Immobilize limb, transport to ASV centre urgently, do NOT cut/suck/tourniquet"
    elif dry:
        action = "Observe 24h at facility - envenomation can be delayed even if bite looks minor"
    else:
        action = "Clean wound, observe 24h, confirm species; seek care if symptoms develop"

    rows.append({
        "case_id": f"SG{i+1:05d}",
        "bite_body_site": site, "time_of_day": tod, "month": month, "season": season,
        "district": district, "activity": act, "minutes_since_bite": mins,
        "local_pain": local_pain, "swelling": swelling, "bleeding_gums_or_wound": bleeding,
        "ptosis_droopy_eyes": ptosis, "breathing_difficulty": breath, "fang_marks": fang,
        "snake_seen": seen, "snake_pattern_reported": pattern,
        # ---- targets ----
        "likely_species": sp, "venom_status": ("DryBite" if dry else venom),
        "venom_type": ("None" if dry else vtype), "severity": severity,
        "recommended_action": action,
    })

fields = list(rows[0].keys())
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

# quick balance report
from collections import Counter
print(f"Wrote {len(rows)} rows -> {OUT}")
for col in ("venom_status","severity","bite_body_site","season"):
    print(f"\n{col}:")
    for k,v in Counter(r[col] for r in rows).most_common():
        print(f"   {k:22s} {v:4d}  ({100*v/len(rows):.1f}%)")
