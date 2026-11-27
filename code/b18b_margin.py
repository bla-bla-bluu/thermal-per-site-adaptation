"""Fixed-margin rules for the guard, on the same candidates and labelled-frame draws as b18_rcguard.py: the guard's
choice replaces theta0 only if its AP50 on the n labelled frames exceeds theta0's by more than d points, d = 1, 2, 5.
Settings and caches as in b18_rcguard.py. Usage: b18b_margin.py [n_workers]; writes results/b18b_margin.json."""
import os, sys, json, glob
import numpy as np
from multiprocessing import Pool
import b18_rcguard as R
from b9_policy import ap_idx
MARGINS = (1, 2, 5)

def margin_rules(FV, ngtv, TA, keys, idxs, rng=None, oob=True):
    """Test AP50 per draw for the plain guard and the margin rules; keys[0] is theta0 (ties go to the earlier key)."""
    names = ["guard"] + [f"margin{d}" for d in MARGINS]
    out = {k: [] for k in names}; dep = {k: [] for k in names}
    for idx in idxs:
        idx = np.asarray(idx)
        if ngtv[idx].sum() == 0:
            for k in names: out[k].append(TA[R.BASE]); dep[k].append(0)
            continue
        sc = np.array([ap_idx(FV[k], ngtv, idx) for k in keys]); best = keys[int(np.argmax(sc))]; gain = sc.max() - sc[0]
        out["guard"].append(TA[best]); dep["guard"].append(int(best != R.BASE))
        for d in MARGINS:
            ok = best != R.BASE and gain > d
            out[f"margin{d}"].append(TA[best] if ok else TA[R.BASE]); dep[f"margin{d}"].append(int(ok))
    return {k: [float(x) for x in v] for k, v in out.items()}, dep

R.rules = margin_rules

if __name__ == "__main__":
    NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8; out = {}
    SC = [s for s, *_ in R.scenarios()]
    with Pool(NW) as p: out["rec"] = dict(x for x in p.map(R.run_rec, SC) if x)
    srcs = [s for s in ("v8s", "coco", "v8m") if glob.glob(f"{R.J}/cache/b12/B12{s}_*_seed0.pkl")]
    with Pool(NW) as p: out["b12"] = dict(x for x in p.map(R.run_src, [(s, sid) for s in srcs for sid in SC]) if x)
    man = json.load(open(f"{R.J}/data/ext/manifest.json"))
    with Pool(NW) as p: out["ext"] = dict(x for x in p.map(R.run_ext, sorted(int(k) for k in man)) if x)
    mids = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(f"{R.J}/data/mot/s*") if os.path.isdir(d))
    with Pool(NW) as p: out["mot"] = dict(x for x in p.map(R.run_mot, mids) if x)
    out["cityscapes"] = R.safe(R.cityscapes)(None)
    json.dump(out, open(f"{R.J}/results/b18b_margin.json", "w"), default=float)
    print("B18B_DONE", flush=True)
