# -*- coding: utf-8 -*-
"""
Multilingual snake-description → standardized medical card  (SnakeGuard AI / Sarpa Raksha)

When no snake photo is available, the patient answers a fixed set of questions BY VOICE in their
own language. Whatever language they use, the output is ONE standardised English "medical card"
for the hospital, plus a shortlist of the most likely species and a venomous/non-venomous lean.

Design notes:
- Questions/options are fully translated for English, Hindi and Marathi (verified). The app supports
  10 languages; the other 7 (ta, te, bn, gu, kn, ml, pa) are marked TODO and fall back to English —
  medical translations must be checked by native speakers before clinical use (do NOT ship unverified).
- The patient never needs expert features (pupil shape, facial pits). Only safe, from-a-distance cues.
- This is a decision *aid*: doctors treat by clinical symptoms; Indian polyvalent ASV covers the Big Four.

Usage:  python src/snake_description.py
"""
import os, json

VERIFIED_LANGS = ["en", "hi", "mr"]
APP_LANGS = ["en", "hi", "mr", "ta", "te", "bn", "gu", "kn", "ml", "pa"]  # ta..pa need verified translations

VENOM = {  # our 15 species
    "Indian_Cobra": "Venomous", "Common_Krait": "Venomous", "Russells_Viper": "Venomous",
    "Saw_Scaled_Viper": "Venomous", "Pit_Viper": "Venomous", "Indian_Cat_Snake": "Mildly venomous",
    "Indian_Rat_Snake": "Non-venomous", "Common_Wolf_Snake": "Non-venomous", "Keelback": "Non-venomous",
    "Indian_Python": "Non-venomous", "Indian_Sand_Boa": "Non-venomous", "Common_Trinket": "Non-venomous",
    "Racer_Snake": "Non-venomous", "Kukri_Snake": "Non-venomous", "Black_Headed_Royal_Snake": "Non-venomous",
}
def pretty(s): return s.replace("_", " ").replace("Russells", "Russell's")

# ---- the schema: fields -> {question per lang, options{medical, labels, species cues}} ----
FIELDS = [
 {"id": "colour", "medical": "Main colour",
  "q": {"en": "What was the snake's main colour?", "hi": "साँप का मुख्य रंग क्या था?", "mr": "सापाचा मुख्य रंग कोणता होता?"},
  "options": [
    {"id": "brown", "medical": "Brown", "label": {"en": "Brown", "hi": "भूरा", "mr": "तपकिरी"},
     "cues": {"Russells_Viper": 1, "Indian_Rat_Snake": 1, "Saw_Scaled_Viper": 1, "Indian_Sand_Boa": 1, "Common_Wolf_Snake": 1}},
    {"id": "black", "medical": "Black", "label": {"en": "Black", "hi": "काला", "mr": "काळा"},
     "cues": {"Common_Krait": 2, "Indian_Cobra": 1, "Common_Wolf_Snake": 1}},
    {"id": "green", "medical": "Green", "label": {"en": "Green", "hi": "हरा", "mr": "हिरवा"},
     "cues": {"Pit_Viper": 3, "Racer_Snake": 1}},
    {"id": "grey", "medical": "Grey", "label": {"en": "Grey", "hi": "स्लेटी", "mr": "करडा"},
     "cues": {"Indian_Cobra": 1, "Common_Krait": 1, "Racer_Snake": 1}},
    {"id": "yellow", "medical": "Yellow / sandy", "label": {"en": "Yellow / sandy", "hi": "पीला / रेतीला", "mr": "पिवळा / वाळूसारखा"},
     "cues": {"Saw_Scaled_Viper": 1, "Indian_Sand_Boa": 1, "Common_Krait": 1}},
    {"id": "mixed", "medical": "Mixed / unsure", "label": {"en": "Mixed / not sure", "hi": "मिश्रित / पता नहीं", "mr": "मिश्र / माहित नाही"}, "cues": {}},
  ]},
 {"id": "pattern", "medical": "Body pattern",
  "q": {"en": "What markings did it have on its body?", "hi": "उसके शरीर पर कैसे निशान थे?", "mr": "त्याच्या अंगावर कोणते नक्षी होते?"},
  "options": [
    {"id": "plain", "medical": "Plain / solid colour", "label": {"en": "Plain, single colour", "hi": "सादा, एक रंग", "mr": "साधा, एकरंगी"},
     "cues": {"Indian_Rat_Snake": 2, "Racer_Snake": 2, "Indian_Sand_Boa": 1, "Kukri_Snake": 1}},
    {"id": "bands", "medical": "Bands/rings around the body", "label": {"en": "Bands or rings around the body", "hi": "शरीर पर छल्ले / पट्टियाँ", "mr": "अंगावर वलये / पट्टे"},
     "cues": {"Common_Krait": 3, "Common_Wolf_Snake": 2}},
    {"id": "chain", "medical": "Chain / diamond blotches on the back", "label": {"en": "Chain or diamond blotches on the back", "hi": "पीठ पर ज़ंजीर/हीरे जैसे धब्बे", "mr": "पाठीवर साखळी/हिऱ्यासारखे ठिपके"},
     "cues": {"Russells_Viper": 3}},
    {"id": "camo", "medical": "Blotchy / camouflage", "label": {"en": "Blotchy, like camouflage", "hi": "धब्बेदार, छलावरण जैसा", "mr": "ठिपकेदार, छद्मावरणासारखा"},
     "cues": {"Indian_Python": 2, "Saw_Scaled_Viper": 1}},
    {"id": "checkered", "medical": "Checkerboard pattern", "label": {"en": "Checkerboard pattern", "hi": "शतरंज जैसा", "mr": "बुद्धिबळासारखा"},
     "cues": {"Keelback": 3}},
    {"id": "wavy", "medical": "Wavy lines / small zig-zag", "label": {"en": "Wavy lines / zig-zag", "hi": "लहरदार रेखाएँ", "mr": "नागमोडी रेषा"},
     "cues": {"Saw_Scaled_Viper": 3}},
  ]},
 {"id": "size", "medical": "Approx length",
  "q": {"en": "About how long was it?", "hi": "यह लगभग कितना लंबा था?", "mr": "तो अंदाजे किती लांब होता?"},
  "options": [
    {"id": "small", "medical": "Short (< 1 ft)", "label": {"en": "Shorter than a ruler (< 1 foot)", "hi": "स्केल से छोटा (< 1 फुट)", "mr": "पट्टीपेक्षा लहान (< 1 फूट)"},
     "cues": {"Saw_Scaled_Viper": 2, "Indian_Sand_Boa": 1, "Kukri_Snake": 1}},
    {"id": "medium", "medical": "Arm length (2-3 ft)", "label": {"en": "About your arm (2-3 feet)", "hi": "आपकी बाँह जितना (2-3 फुट)", "mr": "तुमच्या हातासारखा (2-3 फूट)"},
     "cues": {"Common_Krait": 1, "Indian_Cobra": 1, "Saw_Scaled_Viper": 1, "Common_Wolf_Snake": 1}},
    {"id": "large", "medical": "Broom length (4-5 ft)", "label": {"en": "Broom length (4-5 feet)", "hi": "झाड़ू जितना (4-5 फुट)", "mr": "झाडूसारखा (4-5 फूट)"},
     "cues": {"Indian_Cobra": 2, "Russells_Viper": 1, "Indian_Rat_Snake": 1}},
    {"id": "verylarge", "medical": "Very long (> 5 ft)", "label": {"en": "Longer than a person (> 5 feet)", "hi": "इंसान से लंबा (> 5 फुट)", "mr": "माणसापेक्षा लांब (> 5 फूट)"},
     "cues": {"Indian_Python": 3, "Indian_Rat_Snake": 2}},
  ]},
 {"id": "thickness", "medical": "Body thickness",
  "q": {"en": "Was it thin or thick-bodied?", "hi": "यह पतला था या मोटा?", "mr": "तो बारीक होता की जाड?"},
  "options": [
    {"id": "thin", "medical": "Thin (hose/pencil)", "label": {"en": "Thin, like a hose or pencil", "hi": "पतला, पाइप/पेंसिल जैसा", "mr": "बारीक, नळी/पेन्सिलसारखा"},
     "cues": {"Common_Krait": 1, "Indian_Rat_Snake": 1, "Racer_Snake": 1, "Common_Wolf_Snake": 1}},
    {"id": "thick", "medical": "Thick, heavy-bodied", "label": {"en": "Thick and heavy-bodied", "hi": "मोटा और भारी", "mr": "जाड आणि जड"},
     "cues": {"Russells_Viper": 2, "Indian_Python": 2, "Indian_Sand_Boa": 2}},
  ]},
 {"id": "head", "medical": "Head shape",
  "q": {"en": "Was the head a narrow oval, or a wide triangle?", "hi": "सिर पतला अंडाकार था या चौड़ा त्रिकोण?", "mr": "डोके बारीक अंडाकृती होते की रुंद त्रिकोणी?"},
  "options": [
    {"id": "oval", "medical": "Oval, blends into neck", "label": {"en": "Oval, blends into the neck", "hi": "अंडाकार, गर्दन में मिला", "mr": "अंडाकृती, मानेत मिसळलेले"},
     "cues": {"Indian_Cobra": 1, "Common_Krait": 1, "Indian_Rat_Snake": 1, "Racer_Snake": 1}},
    {"id": "triangle", "medical": "Wide triangle / spade", "label": {"en": "Wide triangle / spade shape", "hi": "चौड़ा त्रिकोण", "mr": "रुंद त्रिकोणी"},
     "cues": {"Russells_Viper": 2, "Saw_Scaled_Viper": 2, "Pit_Viper": 2}},
  ]},
 {"id": "behaviour", "medical": "Behaviour / sound",
  "q": {"en": "Did it do any of these?", "hi": "क्या उसने इनमें से कुछ किया?", "mr": "त्याने यापैकी काही केले का?"},
  "options": [
    {"id": "hood", "medical": "Raised a hood", "label": {"en": "Raised a hood (flattened neck)", "hi": "फन फैलाया", "mr": "फणा काढला"},
     "cues": {"Indian_Cobra": 4}},
    {"id": "loudhiss", "medical": "Loud hiss / rasping sound", "label": {"en": "Loud hiss or rasping sound", "hi": "तेज़ फुफकार / रगड़ की आवाज़", "mr": "मोठा फुत्कार / घासल्याचा आवाज"},
     "cues": {"Russells_Viper": 2, "Saw_Scaled_Viper": 2}},
    {"id": "none", "medical": "Nothing notable / it fled", "label": {"en": "Nothing / it fled", "hi": "कुछ नहीं / भाग गया", "mr": "काही नाही / पळून गेला"}, "cues": {}},
  ]},
 {"id": "habitat", "medical": "Where it happened",
  "q": {"en": "Where did the bite happen?", "hi": "काटने की घटना कहाँ हुई?", "mr": "चावण्याची घटना कुठे झाली?"},
  "options": [
    {"id": "water", "medical": "In / near water", "label": {"en": "In or near water", "hi": "पानी में / पास", "mr": "पाण्यात / जवळ"},
     "cues": {"Keelback": 2}},
    {"id": "grass", "medical": "Tall grass / field", "label": {"en": "In tall grass / a field", "hi": "ऊँची घास / खेत", "mr": "उंच गवत / शेत"},
     "cues": {"Indian_Cobra": 1, "Russells_Viper": 1, "Saw_Scaled_Viper": 1}},
    {"id": "indoors", "medical": "Inside the house", "label": {"en": "Inside the house", "hi": "घर के अंदर", "mr": "घराच्या आत"},
     "cues": {"Common_Krait": 3, "Common_Wolf_Snake": 2}},
    {"id": "logs", "medical": "Under logs / wood pile", "label": {"en": "Under logs / a wood pile", "hi": "लकड़ियों के नीचे", "mr": "लाकडांखाली"},
     "cues": {"Indian_Sand_Boa": 1, "Kukri_Snake": 1}},
  ]},
]

def lang_label(d, lang):
    return d.get(lang) or d.get("en")

def get_questions(lang="en"):
    """Return the questionnaire (question + option labels) in the requested language."""
    if lang not in VERIFIED_LANGS:
        lang = "en"  # unverified languages fall back to English until translations are verified
    out = []
    for f in FIELDS:
        out.append({"id": f["id"], "question": lang_label(f["q"], lang),
                    "options": [{"id": o["id"], "label": lang_label(o["label"], lang)} for o in f["options"]]})
    return out

def build_medical_card(answers):
    """answers = {field_id: option_id}. Returns the standardized English card + species ranking."""
    lines, scores = [], {}
    for f in FIELDS:
        oid = answers.get(f["id"])
        opt = next((o for o in f["options"] if o["id"] == oid), None)
        if not opt:
            continue
        lines.append((f["medical"], opt["medical"]))
        for sp, w in opt.get("cues", {}).items():
            scores[sp] = scores.get(sp, 0) + w
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
    top5 = [(pretty(sp), VENOM[sp], w) for sp, w in ranked]
    # venom lean from the top species (weighted)
    ven = sum(w for sp, w in ranked if VENOM[sp] == "Venomous")
    non = sum(w for sp, w in ranked if VENOM[sp] == "Non-venomous")
    lean = "VENOMOUS" if ven > non else ("NON-VENOMOUS" if non > ven else "UNCERTAIN")
    return {"card": lines, "top5": top5, "venom_lean": lean, "ven_score": ven, "non_score": non}

def render(result, lang="en"):
    print("=" * 58)
    print(f"  SNAKE DESCRIPTION (patient-reported, input lang: {lang})")
    print("=" * 58)
    for label, val in result["card"]:
        print(f"  {label:20s}: {val}")
    print("  " + "-" * 54)
    print("  LIKELY SPECIES (top 5):")
    for name, venom, w in result["top5"]:
        print(f"    - {name:22s} [{venom}]")
    print("  " + "-" * 54)
    print(f"  ASSESSMENT: description leans -> {result['venom_lean']}")
    print("  Note: fail-safe -> if uncertain, treat as venomous. Doctors treat by")
    print("  clinical symptoms; Indian polyvalent ASV covers the Big Four.")

if __name__ == "__main__":
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    # dump the schema for the app/team
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "data", "reference", "snake_description_schema.json")
    json.dump({"verified_langs": VERIFIED_LANGS, "app_langs": APP_LANGS, "fields": FIELDS},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Schema written ->", out, "\n")

    # demo: patient (in Hindi) describes a Russell's-viper-like snake
    print(">>> Example: patient answering in Hindi")
    for q in get_questions("hi")[:2]:
        print("   Q:", q["question"])
    answers = {"colour": "brown", "pattern": "chain", "size": "medium",
               "thickness": "thick", "head": "triangle", "behaviour": "loudhiss", "habitat": "grass"}
    render(build_medical_card(answers), lang="hi")

    print("\n>>> Example 2: nocturnal, banded, indoors (krait-like)")
    render(build_medical_card({"colour": "black", "pattern": "bands", "size": "medium",
                               "thickness": "thin", "head": "oval", "behaviour": "none", "habitat": "indoors"}))
