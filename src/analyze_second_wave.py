"""Stats for the second wave (numpy only): item-clustered gold-stratified paired bootstrap."""
import csv, json, sys, os
import numpy as np
R = sys.argv[1]
SEEDS = [42, 13, 100]
sfx = lambda s: "" if s == 42 else f"_seed{s}"
def load(path):
    if not os.path.isfile(path): return None
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    g = "gold_label_id" if "gold_label_id" in rows[0] else "gold_id"
    p = "predicted_label_id" if "predicted_label_id" in rows[0] else "predicted_id"
    gold = np.array([int(r[g]) for r in rows]); pred = np.array([int(r[p]) for r in rows])
    probs = None
    if "prob_entailment" in rows[0]:
        probs = np.array([[float(r["prob_entailment"]), float(r["prob_neutral"]), float(r["prob_contradiction"])] for r in rows])
    return gold, pred, probs
def ece(gold, probs, bins=15):
    c = probs.max(1); p = probs.argmax(1); e = 0.0
    idx = np.minimum((c * bins).astype(int), bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(c[m].mean() - (p[m] == gold[m]).mean())
    return 100 * e
def paths(study, arm, s):
    if study == "mbert":
        if arm == "baseline": return f"{R}/mbert_zero_shot_baseline{sfx(s)}/arabic_test_predictions.csv"
        return f"{R}/second_encoder/mbert/{arm}{sfx(s)}/arabic_test_predictions.csv"
    n = study
    if n == 105696:
        return f"{R}/xlmr_parallel_consistency{sfx(s)}/arabic_test_predictions.csv" if arm == "consistency" else f"{R}/xlmr_parallel_arm_ar_ce{sfx(s)}/arabic_test_predictions.csv"
    return f"{R}/data_size/ar/{arm}_n{n}{sfx(s)}/arabic_test_predictions.csv"
rng = np.random.default_rng(2026)
def boot(cand, ref, gold, B=10000):
    # cand/ref: seeds x items correctness; stratified by gold, items shared across seeds
    d = (cand - ref).mean(0)  # per-item mean diff across seeds
    strata = [np.flatnonzero(gold == c) for c in range(3)]
    stats = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
        stats[b] = d[idx].mean()
    return 100 * d.mean(), 100 * np.percentile(stats, 2.5), 100 * np.percentile(stats, 97.5)
out = {}
def study(name, arms, ref="consistency"):
    res = {}
    data = {a: {s: load(paths(name, a, s)) for s in SEEDS} for a in arms}
    gold = next(v[0] for a in arms for v in data[a].values() if v is not None)
    for a in arms:
        got = {s: v for s, v in data[a].items() if v is not None}
        if not got: continue
        accs = [100 * (v[1] == v[0]).mean() for v in got.values()]
        eces = [ece(v[0], v[2]) for v in got.values() if v[2] is not None]
        r = {"seeds": list(got), "acc": accs, "mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
             "ece_mean": float(np.mean(eces)) if eces else None}
        if a != ref:
            common = [s for s in got if data[ref][s] is not None]
            if common:
                C = np.stack([(data[a][s][1] == gold) for s in common]).astype(float)
                Rr = np.stack([(data[ref][s][1] == gold) for s in common]).astype(float)
                m, lo, hi = boot(C, Rr, gold)
                r["minus_ref"] = {"seeds": common, "diff": m, "ci": [lo, hi],
                                  "per_seed": [100 * (C[i].mean() - Rr[i].mean()) for i in range(len(common))]}
        res[a] = r
    return res
out["mbert"] = study("mbert", ["baseline", "consistency", "ar_ce", "bi_ce", "shuffled_kl"])
out["data_size"] = {n: study(n, ["consistency", "ar_ce"]) for n in [13212, 26424, 52848, 105696]}
json.dump(out, open(sys.argv[2], "w"), indent=1)
def show(tag, res):
    for a, r in res.items():
        s = f"{tag:>8} {a:12} n={len(r['seeds'])} acc {r['mean']:.2f}±{r['sd']:.2f} ece {r['ece_mean'] if r['ece_mean'] is None else round(r['ece_mean'],2)}"
        if "minus_ref" in r:
            mr = r["minus_ref"]; s += f" | minus cons {mr['diff']:+.2f} [{mr['ci'][0]:+.2f},{mr['ci'][1]:+.2f}] per-seed {[round(x,2) for x in mr['per_seed']]}"
        print(s)
show("mbert", out["mbert"])
for n, r in out["data_size"].items(): show(str(n), r)
