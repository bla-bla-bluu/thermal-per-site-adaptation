"""Development comparison on the gap window (no method uses it): FLIX rules (results/b27_dev.json) and frame-selection
rules (results/b28_gap.json) against fine-tuning on random validation frames, over independent units. Returns, per
method, the mean gap AP50 over units, the per-unit difference to fine-tuning, its bootstrap interval and the Wilcoxon p."""
import os, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from flix2_rules import ap_idx, unit, G5

R = Path(os.environ.get("JROOT", Path(__file__).resolve().parent.parent)) / "results"

def compare(nboot=10000, seed=1):
    D = json.loads((R / "b27_dev.json").read_text()); B = json.loads((R / "b28_gap.json").read_text())
    em = json.loads((R / "ext_manifest.json").read_text())
    keys = [k for k, e in D.items() if e.get("nG", 0) > 0 and "gap" in e and k in B and B[k].get("spread") is not None]
    vals = {}
    for k in keys:
        e = D[k]; fm = {l: v[0] for l, v in e["V"].items()}; ngt = e["V"]["0.0"][1]
        S = {l: ap_idx(fm[l], ngt, np.arange(e["nV"])) for l in G5}; lam = max(G5, key=lambda l: (round(S[l], 6), float(l)))
        vals[k] = {"Source detector": e["gap_base"], "Fine-tuning, random validation frames": e["gap"]["ft"]["1.0"],
                   "FLIX (cross-fitted weight)": e["gap"]["ft"][lam], "Fixed weight 0.75": e["gap"]["ft"]["0.75"],
                   "Fixed weight 0.9": e["gap"]["ft"]["0.9"], "Soup of the fine-tuned models": e["gap"]["soup"]["1.0"],
                   "Fine-tuning, random pool frames": B[k].get("ftp"), "Busy frames": B[k]["busy"], "Spread frames": B[k]["spread"]}
    U = {}
    for k in keys: U.setdefault(unit(D[k], em), []).append(k)
    ref = "Fine-tuning, random validation frames"; out = {}
    for m in vals[keys[0]]:
        um = np.array([np.mean([vals[k][m] for k in ks if vals[k][m] is not None]) if any(vals[k][m] is not None for k in ks) else np.nan for ks in U.values()])
        ur = np.array([np.mean([vals[k][ref] for k in ks]) for ks in U.values()])
        ok = ~np.isnan(um); d = um[ok] - ur[ok]; rng = np.random.default_rng(seed)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)]
        out[m] = {"mean": float(np.nanmean(um)), "diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                  "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                  "harm": int(sum(vals[k][m] is not None and vals[k][m] < vals[k]["Source detector"] - 2 for k in keys))}
    return out, len(U), len(keys)

if __name__ == "__main__":
    o, nu, nk = compare()
    for m, r in o.items(): print(f"{m:40s} {r['mean']:6.1f} {r['diff']:+6.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] p {r['p']:.4f} harm {r['harm']}")
