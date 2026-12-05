"""
Fusion engine — SnakeGuard AI
Combines the three evidence sources into one triage decision:

  1. snake_photo  -> species (=> which antivenom)          [YOLO-cls, train_species.py]
  2. bite_mark    -> venom_status + severity (=> emergency) [YOLO-detect, train_bite.py]
  3. questionnaire-> species / venom / severity             [tabular, train_tabular.py]
                     (also the fallback for species when NO photo is captured)

Rules:
  - SPECIES : trust the photo if its confidence is high; else use the questionnaire's
              reported-appearance guess. Species -> antivenom.
  - VENOM   : fail-safe OR — if any source says venomous with reasonable confidence, treat as venomous.
  - SEVERITY: fail-safe MAX — always take the worst severity across sources (life-critical).
  - ALERT   : if severity >= Moderate OR venomous -> alert nearest hospital + enable ambulance speed-dial.
"""
import os, sys, joblib, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252
except Exception: pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models", "tabular")

SEVERITY_ORDER = ["None", "Mild", "Moderate", "Severe", "Critical"]

# species -> antivenom guidance (Indian polyvalent ASV covers the Big Four)
BIG_FOUR = {"Indian_Cobra", "Common_Krait", "Russells_Viper", "Saw_Scaled_Viper"}
def antivenom_for(species, venom_status):
    if species in BIG_FOUR:
        return "Indian Polyvalent ASV — EFFECTIVE. Administer at ASV centre per protocol."
    if species == "Pit_Viper":
        return "Polyvalent ASV NOT reliably effective — supportive care; consult toxicologist."
    if venom_status in ("NonVenomous", "None"):
        return "No antivenom needed — wound care + observation."
    if species == "Indian_Cat_Snake":
        return "No ASV needed — mild local effects; local care + observe."
    return "Species unclear — treat by syndrome; keep polyvalent ASV ready if envenomation signs appear."

_cache = {}
def _load(name):
    if name not in _cache:
        _cache[name] = joblib.load(os.path.join(MODELS, f"tabular_{name}.joblib"))
    return _cache[name]

def _predict(name, answers):
    clf = _load(name)
    X = pd.DataFrame([answers])
    proba = clf.predict_proba(X)[0]
    classes = clf.classes_
    i = proba.argmax()
    return str(classes[i]), float(proba[i])

def _sev_max(*sevs):
    sevs = [s for s in sevs if s is not None]
    return max(sevs, key=lambda s: SEVERITY_ORDER.index(s)) if sevs else "None"

def fuse(questionnaire, photo_species=None, bite_pred=None, photo_conf_threshold=0.55):
    """
    questionnaire : dict of the 15 input fields (see data dictionary)
    photo_species : (species:str, conf:float) from snake-photo model, or None if no photo
    bite_pred     : (venom_status:str, severity:str, conf:float) from bite-mark model, or None
    """
    # --- tabular (always available) ---
    sp_t, sp_t_c = _predict("likely_species", questionnaire)
    vn_t, vn_t_c = _predict("venom_status",   questionnaire)
    sv_t, sv_t_c = _predict("severity",       questionnaire)

    # --- species: photo wins if confident, else questionnaire appearance ---
    if photo_species and photo_species[1] >= photo_conf_threshold:
        species, species_conf, species_src = photo_species[0], photo_species[1], "snake_photo"
    else:
        species, species_conf, species_src = sp_t, sp_t_c, "questionnaire_appearance"
        if photo_species:
            species_src = "questionnaire (photo too low-confidence)"

    # --- venom: fail-safe OR ---
    venom_votes = [(vn_t, vn_t_c)]
    if bite_pred: venom_votes.append((bite_pred[0], bite_pred[2]))
    if species in BIG_FOUR or species == "Pit_Viper": venom_votes.append(("Venomous", species_conf))
    venomous = any(v[0] == "Venomous" and v[1] >= 0.45 for v in venom_votes)
    dry = any(v[0] == "DryBite" for v in venom_votes) and not venomous
    venom_status = "Venomous" if venomous else ("DryBite" if dry else vn_t)

    # --- severity: fail-safe MAX ---
    severity = _sev_max(sv_t, bite_pred[1] if bite_pred else None)
    if venomous and SEVERITY_ORDER.index(severity) < SEVERITY_ORDER.index("Moderate"):
        severity = "Moderate"  # never under-triage a venomous bite

    # --- action / alert ---
    emergency = SEVERITY_ORDER.index(severity) >= SEVERITY_ORDER.index("Moderate") or venomous
    critical  = SEVERITY_ORDER.index(severity) >= SEVERITY_ORDER.index("Severe")
    decision = {
        "species": species, "species_confidence": round(species_conf, 2), "species_source": species_src,
        "venom_status": venom_status, "severity": severity,
        "antivenom": antivenom_for(species, venom_status),
        "alert_nearest_hospital": emergency,
        "enable_ambulance_speeddial": emergency,
        "auto_call_ambulance_prompt": critical,
        "tabular_raw": {"species": (sp_t, round(sp_t_c,2)),
                        "venom": (vn_t, round(vn_t_c,2)),
                        "severity": (sv_t, round(sv_t_c,2))},
    }
    return decision

def _print(title, q, decision):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    print(f"  SPECIES   : {decision['species']}  (conf {decision['species_confidence']}, via {decision['species_source']})")
    print(f"  VENOM     : {decision['venom_status']}")
    print(f"  SEVERITY  : {decision['severity']}")
    print(f"  ANTIVENOM : {decision['antivenom']}")
    print(f"  ── ACTION ──")
    print(f"    Alert nearest hospital     : {decision['alert_nearest_hospital']}")
    print(f"    Ambulance speed-dial       : {decision['enable_ambulance_speeddial']}")
    print(f"    Prompt auto-call ambulance : {decision['auto_call_ambulance_prompt']}")

if __name__ == "__main__":
    base = dict(bite_body_site="Foot_Ankle", time_of_day="Evening", month="Jul", season="Monsoon",
                district="Raigad", activity="Farming_Field", minutes_since_bite=60,
                local_pain="None", swelling="None", bleeding_gums_or_wound="No",
                ptosis_droopy_eyes="No", breathing_difficulty="No", fang_marks="None",
                snake_seen="No", snake_pattern_reported="Not_Seen")

    # A) Photo captured: clear Russell's viper + hemotoxic symptoms + bite model agrees
    qA = {**base, "local_pain":"Severe", "swelling":"Severe", "bleeding_gums_or_wound":"Yes",
          "fang_marks":"Pair", "snake_seen":"Yes", "snake_pattern_reported":"Chain_Oval_Spots"}
    dA = fuse(qA, photo_species=("Russells_Viper", 0.92), bite_pred=("Venomous","Severe",0.83))
    _print("A) Photo captured — Russell's viper, hemotoxic", qA, dA)

    # B) NO photo — nocturnal krait, minimal local signs, neuro symptoms (appearance via questionnaire)
    qB = {**base, "time_of_day":"Night", "activity":"Sleeping", "local_pain":"None", "swelling":"None",
          "ptosis_droopy_eyes":"Yes", "breathing_difficulty":"Yes", "fang_marks":"None",
          "snake_seen":"No", "snake_pattern_reported":"Not_Seen"}
    dB = fuse(qB, photo_species=None, bite_pred=("Venomous","Severe",0.6))
    _print("B) NO photo — night krait via questionnaire (neurotoxic)", qB, dB)

    # C) Non-venomous rat snake photo, mild
    qC = {**base, "local_pain":"Mild", "swelling":"Mild", "fang_marks":"Rows",
          "snake_seen":"Yes", "snake_pattern_reported":"Plain_Long_Body"}
    dC = fuse(qC, photo_species=("Indian_Rat_Snake", 0.88), bite_pred=("NonVenomous","Mild",0.7))
    _print("C) Photo — non-venomous rat snake, mild", qC, dC)
