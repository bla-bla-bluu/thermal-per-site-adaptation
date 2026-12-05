"""Gap-window comparison of the frame-selection rules (results/b28_gap.json) with fine-tuning on random validation frames
(results/b27_dev.json, lam = 1) and on random pool frames (ftp), over independent units; the gap window is used by no
method. Usage: select_rules_gap.py [split]  (split gap by default; test once the rule is fixed)"""
import os, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flix2_rules import unit

R = Path(os.environ.get("JROOT", Path(__file__).resolve().parent.parent)) / "results"

def main(split="gap"):
    B = json.loads((R / f"b28_{split}.json").read_text()); emani = json.loads((R / "ext_manifest.json").read_text())
    if split == "gap":
        D = json.loads((R / "b27_dev.json").read_text())
        ref = {k: e["gap"]["ft"]["1.0"] for k, e in D.items() if e.get("nG", 0) > 0 and "gap" in e}
    else:
        F = json.loads((R / "b25_flix.json").read_text()); ref = {k: e["test"]["1.0"] if "test" in e else e["base"] for k, e in F.items()}
        for k, e in F.items(): B.setdefault(k, {}); B[k]["base"] = e["base"]; B[k]["flix"] = e["flix"]
    keys = [k for k in B if k in ref and all(B[k].get(m) is not None for m in ("spread", "busy", "base"))]
    meths = ["base", "ft", "ftp", "spread", "busy"] + (["flix"] if split == "test" else [])
    val = {m: {k: (ref[k] if m == "ft" else B[k].get(m)) for k in keys} for m in meths}
    U = {}
    for k in keys:
        e = B[k]; U.setdefault(unit(e, emani), []).append(k)
    def um(m): return np.array([np.mean([val[m][k] for k in ks if val[m][k] is not None]) if any(val[m][k] is not None for k in ks) else np.nan for ks in U.values()])
    print(f"{split}: runs {len(keys)}, units {len(U)}")
    for m in meths:
        v = [x for x in val[m].values() if x is not None]; print(f"  {m:7s} mean over runs {np.mean(v):6.2f}  over units {np.nanmean(um(m)):6.2f}  harm runs {sum(val[m][k] is not None and val[m][k] < val['base'][k] - 2 for k in keys)}")
    for a, b in (("spread", "ft"), ("busy", "ft"), ("spread", "ftp"), ("busy", "ftp"), ("busy", "spread")) + ((("flix", "ft"),) if split == "test" else ()):
        x, y = um(a), um(b); ok = ~(np.isnan(x) | np.isnan(y)); d = x[ok] - y[ok]
        rng = np.random.default_rng(1); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        print(f"  {a} - {b}: {d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  better {int((d > 0).sum())} worse {int((d < 0).sum())}  p {wilcoxon(d).pvalue:.4f}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gap")
