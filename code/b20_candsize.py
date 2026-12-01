"""Guard performance against the size of the candidate set, on the 23 recordings and the labelled-frame draws of
b9_policy.py (n = 10, 50 draws, seeds 0-2). Candidate sets, all containing theta0:
  C2    theta0 and the final epoch of the main trajectory
  C11   theta0 and epochs 5, 10, ..., 50 of the main trajectory
  C51   theta0 and the 50 epochs of the main trajectory (the default guard)
  C201  theta0 and the 50 epochs of each of the four trajectories
Per draw: the test AP50 of the chosen candidate, its AP50 on the labelled frames, and the mean over the candidates of
(AP50 on the labelled frames minus test AP50), so that selection optimism = (chosen val - chosen test) - that mean.
Usage: b20_candsize.py [n_workers]; writes results/b20_candsize.json."""
import os, sys, json
import numpy as np
from multiprocessing import Pool
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, draws, L
def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
BASE = ("0", 0); ORDER = {"0": 0, "STm": 1, "STne": 2, "STpe": 3, "STsrc": 4}

def one(sid):
    t = tag(sid); gv, gt = L(f"{J}/cache/b9/gt_{t}_val.pkl"), L(f"{J}/cache/b9/gt_{t}_test.pkl"); nv, nt = len(gv), len(gt)
    bp = L(f"{J}/cache/b6/baseline_{t}.pkl"); fm0v, ngtv = fmatch(gv, bp["val"]); base = ap_idx(*fmatch(gt, bp["test"]), np.arange(nt))
    R = {"base": base, "seeds": []}
    for seed in (0, 1, 2):
        TA = {BASE: base}; FV = {BASE: fm0v}
        for pre in ("STm", "STne", "STpe", "STsrc"):
            f = f"{J}/cache/b9/{pre}_{t}_seed{seed}.pkl"
            if not os.path.exists(f): continue
            c = L(f)
            for e in sorted(c["test"]): TA[(pre, e)] = ap_idx(*fmatch(gt, c["test"][e]), np.arange(nt)); FV[(pre, e)] = fmatch(gv, c["val"][e])[0]
        allk = sorted(TA, key=lambda k: (ORDER[k[0]], k[1])); main = [k for k in allk if k[0] == "STm"]
        sets = {"C2": [BASE, main[-1]], "C11": [BASE] + [k for k in main if k[1] % 5 == 0], "C51": [BASE] + main, "C201": allk}
        o = {}
        for nm, keys in sets.items():
            test_c, val_c, gap_c = [], [], []
            for idx in draws(sid, seed, 10, "random", nv):
                idx = np.asarray(idx)
                if ngtv[idx].sum() == 0: test_c.append(base); val_c.append(np.nan); gap_c.append(np.nan); continue
                sc = np.array([ap_idx(FV[k], ngtv, idx) for k in keys]); best = keys[int(np.argmax(sc))]
                test_c.append(TA[best]); val_c.append(float(sc.max())); gap_c.append(float(np.mean([sc[i] - TA[k] for i, k in enumerate(keys)])))
            o[nm] = {"test": test_c, "val": val_c, "meangap": gap_c, "n": len(keys)}
        R["seeds"].append(o)
    print(t, round(base, 1), {nm: round(float(np.mean([np.mean(s[nm]["test"]) for s in R["seeds"]])), 1) for nm in sets}, flush=True)
    return t, R

if __name__ == "__main__":
    NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with Pool(NW) as p: out = dict(p.map(one, [s for s, *_ in scenarios()]))
    json.dump(out, open(f"{J}/results/b20_candsize.json", "w"), default=float)
    print("B20_DONE", flush=True)
