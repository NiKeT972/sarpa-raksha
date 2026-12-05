# -*- coding: utf-8 -*-
"""
Monte Carlo validation of the fail-safe fusion policy (paper Section IV-H, Table VIII).
Reproducible: N synthetic bite cases, each with a true severity tier. Three signals
(questionnaire RF, wound-photo venom classifier, species classifier) each report the
true tier with probability = its own MEASURED accuracy, otherwise a uniformly-random
wrong tier ("coin flip weighted by accuracy"). Three decision policies are compared:
  A. Best single signal  (questionnaire only)
  B. Soft / averaged fusion (round the mean of the three estimates)  -- SmartSerpent-style
  C. Sarpa Raksha OR/MAX fusion (worst-case severity across all signals)
Reports under-triage (decision < truth), over-triage (decision > truth), exact match.
This is simulated data — it tests the decision RULE given measured component accuracies,
not real-world triage performance.
"""
import numpy as np, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 20000
SEED = 42
TIERS = [0, 1, 2]                       # 0 = mild, 1 = moderate, 2 = severe
TIER_PRIOR = [0.45, 0.30, 0.25]         # realistic skew: most bites non-severe / dry
# measured accuracies (Tables V–VII and the tabular questionnaire model)
ACC = {"questionnaire": 0.930,          # RF severity accuracy
       "wound_venom":  0.897,           # EfficientNet-V2-S venom task accuracy
       "species":      0.836}           # YOLOv11n-cls species accuracy

def noisy_signal(true_tier, acc, rng):
    """Return true tier with prob=acc, else a uniformly-random wrong tier."""
    correct = rng.random(true_tier.shape) < acc
    wrong = rng.integers(0, len(TIERS) - 1, size=true_tier.shape)   # 0..1
    wrong = wrong + (wrong >= true_tier)                            # skip the true tier -> a wrong one
    return np.where(correct, true_tier, wrong)

def rates(decision, truth):
    under = float(np.mean(decision < truth))
    over = float(np.mean(decision > truth))
    exact = float(np.mean(decision == truth))
    return round(under * 100, 2), round(over * 100, 2), round(exact * 100, 2)

def main():
    rng = np.random.default_rng(SEED)
    truth = rng.choice(TIERS, size=N, p=TIER_PRIOR)
    s_q = noisy_signal(truth, ACC["questionnaire"], rng)
    s_w = noisy_signal(truth, ACC["wound_venom"], rng)
    s_s = noisy_signal(truth, ACC["species"], rng)

    # A. best single signal (questionnaire only)
    A = s_q
    # B. soft / averaged fusion (round mean)
    B = np.rint((s_q + s_w + s_s) / 3.0).astype(int)
    # C. OR / MAX fusion (worst-case severity)
    C = np.maximum.reduce([s_q, s_w, s_s])

    out = {"n": N, "seed": SEED, "tiers": TIERS, "tier_prior": TIER_PRIOR, "accuracies": ACC,
           "policies": {}}
    for name, dec in [("A_best_single_questionnaire", A),
                      ("B_soft_averaged", B),
                      ("C_ormax", C)]:
        u, o, e = rates(dec, truth)
        out["policies"][name] = {"under_triage_pct": u, "over_triage_pct": o, "exact_pct": e}

    os.makedirs(os.path.join(ROOT, "models", "metrics"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "models", "metrics", "fusion_sim.json"), "w"), indent=2)

    print(f"Monte Carlo fusion validation (N={N}, seed={SEED})")
    print(f"  tier prior {TIER_PRIOR}, accuracies {ACC}\n")
    print(f"{'Policy':40s} {'Under':>7s} {'Over':>7s} {'Exact':>7s}")
    labels = {"A_best_single_questionnaire": "A. Best single signal (questionnaire)",
              "B_soft_averaged": "B. Soft/averaged fusion (SmartSerpent-style)",
              "C_ormax": "C. Sarpa Raksha OR/MAX fusion"}
    for k, v in out["policies"].items():
        print(f"{labels[k]:40s} {v['under_triage_pct']:6.2f}% {v['over_triage_pct']:6.2f}% {v['exact_pct']:6.2f}%")
    print(f"\n-> models/metrics/fusion_sim.json")

if __name__ == "__main__":
    main()
