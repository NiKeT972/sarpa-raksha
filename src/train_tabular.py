"""
Tabular questionnaire model — SnakeGuard AI
Input : questionnaire answers (bite site, time, symptoms, fang marks, reported snake pattern, ...)
Output: likely_species, venom_status, severity   (each with probability/confidence)

This is the branch used when NO clear snake photo is captured — the reported appearance
(`snake_pattern_reported`) lets it still guess the species, and the symptoms drive severity.
Trains 3 RandomForest heads and saves them (+ the shared encoder) to models/tabular/.
"""
import os, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV  = os.path.join(ROOT, "data", "tabular", "snakebite_questionnaire_synthetic.csv")
OUT  = os.path.join(ROOT, "models", "tabular"); os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(CSV, keep_default_na=False)  # keep_default_na: don't turn the string "None" (a severity level) into NaN

INPUTS = ["bite_body_site","time_of_day","month","season","district","activity",
          "minutes_since_bite","local_pain","swelling","bleeding_gums_or_wound",
          "ptosis_droopy_eyes","breathing_difficulty","fang_marks","snake_seen",
          "snake_pattern_reported"]
TARGETS = ["likely_species","venom_status","severity"]

cat = [c for c in INPUTS if df[c].dtype == object]
num = [c for c in INPUTS if c not in cat]
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                         ("num", "passthrough", num)])

X = df[INPUTS]
metrics = {}
for tgt in TARGETS:
    y = df[tgt]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = Pipeline([("pre", pre),
                    ("rf", RandomForestClassifier(n_estimators=300, random_state=42,
                                                  class_weight="balanced", n_jobs=-1))])
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred); f1 = f1_score(yte, pred, average="macro")
    metrics[tgt] = (acc, f1)
    joblib.dump(clf, os.path.join(OUT, f"tabular_{tgt}.joblib"))
    print(f"\n===== {tgt} =====  acc={acc:.3f}  macro-F1={f1:.3f}")
    print(classification_report(yte, pred, zero_division=0))

# feature importance for severity (which questionnaire items matter most)
sev = joblib.load(os.path.join(OUT, "tabular_severity.joblib"))
ohe_names = sev.named_steps["pre"].get_feature_names_out()
imp = sev.named_steps["rf"].feature_importances_
top = sorted(zip(ohe_names, imp), key=lambda t: -t[1])[:12]
print("\nTop drivers of SEVERITY prediction:")
for name, w in top: print(f"   {w:.3f}  {name}")

print("\nSaved models ->", OUT)
print("Summary:", {k: f"acc={v[0]:.2f}" for k, v in metrics.items()})
