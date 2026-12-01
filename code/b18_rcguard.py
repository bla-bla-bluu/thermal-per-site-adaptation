"""Bootstrap filter for the few-label guard. The guard deploys the candidate (theta0 or a student checkpoint) with the best
AP50 on n labelled validation frames. Two filters decide whether a student may replace theta0 (empirical rules without a
guaranteed error rate):
  paired  B = 1000 bootstrap resamples of the n frames; gain_b = AP50(chosen) - AP50(theta0) on resample b; the chosen
          student is deployed only if the alpha-quantile of gain_b is above 0
  oob     selection-aware: for each of B = 200 resamples, the selection is rerun on the resample and the gain of its
          winner over theta0 is measured on the frames left out of it; the full-sample winner is deployed only if the
          alpha-quantile of these gains is above 0
Resamples without a person (paired) or without a person among the left-out frames (oob) are skipped; with fewer than
20 usable resamples theta0 is kept. alpha (a quantile setting) = 0.1 is the default; 0.05, 0.2 and 0.3 trace the trade-off.
Candidates: theta0 and the 50 epochs of the main trajectory (M); for the 23 recordings also the four trajectories (ALL,
paired rule). Labelled frames: the 50 random draws of b9_policy.py (n = 5, 10, 20 for the 23 recordings, n = 10 elsewhere).
Settings: the 23 recordings (cache/b9); other source detectors (cache/b12: v8s, coco, v8m); CAMEL and BIRDSAI (cache/ext);
MOTChallenge (cache/mot); Cityscapes -> Foggy Cityscapes (cache/cityscapes). Per draw the test AP50 of each rule's
deployed model is kept. Usage: b18_rcguard.py [n_workers]; writes results/b18_rcguard.json."""
import os, sys, json, glob, pickle
import numpy as np
from multiprocessing import Pool
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, draws, L
from selection_study_helpers import load_gt
def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
ALPHAS = (0.05, 0.1, 0.2, 0.3); BP, BO, MINB = 1000, 200, 20
BASE = ("0", 0); ORDER = {"0": 0, "STm": 1, "STne": 2, "STpe": 3, "STsrc": 4}

def rules(FV, ngtv, TA, keys, idxs, rng, oob=True):
    """Test AP50 per draw for the plain guard and the paired and oob rules; keys[0] is theta0 (ties go to the earlier key)."""
    names = ["guard"] + [f"paired{a}" for a in ALPHAS] + ([f"oob{a}" for a in ALPHAS] if oob else [])
    out = {k: [] for k in names}; dep = {k: [] for k in names}
    for idx in idxs:
        idx = np.asarray(idx); n = len(idx)
        if ngtv[idx].sum() == 0:
            for k in names: out[k].append(TA[BASE]); dep[k].append(0)
            continue
        sc = np.array([ap_idx(FV[k], ngtv, idx) for k in keys]); best = keys[int(np.argmax(sc))]
        out["guard"].append(TA[best]); dep["guard"].append(int(best != BASE))
        if best == BASE:
            for k in names[1:]: out[k].append(TA[BASE]); dep[k].append(0)
            continue
        R = rng.integers(0, n, (BP, n)); g = []
        for r in R:
            ir = idx[r]
            if ngtv[ir].sum() == 0: continue
            g.append(ap_idx(FV[best], ngtv, ir) - ap_idx(FV[BASE], ngtv, ir))
        for a in ALPHAS:
            ok = len(g) >= MINB and np.quantile(g, a) > 0
            out[f"paired{a}"].append(TA[best] if ok else TA[BASE]); dep[f"paired{a}"].append(int(ok))
        if not oob: continue
        R = rng.integers(0, n, (BO, n)); g = []
        for r in R:
            ib = idx[r]; ob = idx[np.setdiff1d(np.arange(n), r)]
            if len(ob) == 0 or ngtv[ob].sum() == 0 or ngtv[ib].sum() == 0: continue
            w = keys[int(np.argmax([ap_idx(FV[k], ngtv, ib) for k in keys]))]
            g.append(ap_idx(FV[w], ngtv, ob) - ap_idx(FV[BASE], ngtv, ob))
        for a in ALPHAS:
            ok = len(g) >= MINB and np.quantile(g, a) > 0
            out[f"oob{a}"].append(TA[best] if ok else TA[BASE]); dep[f"oob{a}"].append(int(ok))
    return {k: [float(x) for x in v] for k, v in out.items()}, {k: dep[k] for k in names}

def setting(gv, gt, bval, btest, trajs, idx_fn, ns=(10,), multi=False, seed_tag=0):
    """trajs[seed] = {prefix: cache with 'val' and 'test' per epoch}; idx_fn(seed, n, nv) gives the draws."""
    nv, nt = len(gv), len(gt); fm0v, ngtv = fmatch(gv, bval); base = ap_idx(*fmatch(gt, btest), np.arange(nt))
    R = {"base": base, "seeds": []}
    for seed, C in enumerate(trajs):
        if not C or "STm" not in C: continue
        TA = {BASE: base}; FV = {BASE: fm0v}
        for pre, c in C.items():
            for e in sorted(c["test"]): TA[(pre, e)] = ap_idx(*fmatch(gt, c["test"][e]), np.arange(nt)); FV[(pre, e)] = fmatch(gv, c["val"][e])[0]
        kM = [BASE] + [k for k in sorted(TA, key=lambda k: (ORDER[k[0]], k[1])) if k[0] == "STm"]
        kA = [BASE] + [k for k in sorted(TA, key=lambda k: (ORDER[k[0]], k[1])) if k != BASE]
        o = {"final": TA[kM[-1]], "test_best": max(TA[k] for k in kM)}
        for n in ns:
            rng = np.random.default_rng([18, seed_tag, seed, n]); idxs = idx_fn(seed, n, nv)
            o[f"M_n{n}"] = rules(FV, ngtv, TA, kM, idxs, rng)
            if multi and len(C) > 1: o[f"ALL_n{n}"] = rules(FV, ngtv, TA, kA, idxs, rng, oob=False)
        R["seeds"].append(o)
    return R

def rec23(sid):
    t = tag(sid); gv, gt = L(f"{J}/cache/b9/gt_{t}_val.pkl"), L(f"{J}/cache/b9/gt_{t}_test.pkl"); bp = L(f"{J}/cache/b6/baseline_{t}.pkl")
    trajs = [{pre: L(f) for pre in ("STm", "STne", "STpe", "STsrc") if os.path.exists(f := f"{J}/cache/b9/{pre}_{t}_seed{s}.pkl")} for s in (0, 1, 2)]
    R = setting(gv, gt, bp["val"], bp["test"], trajs, lambda s, n, nv: draws(sid, s, n, "random", nv), ns=(5, 10, 20), multi=True, seed_tag=sid)
    print("rec", t, round(R["base"], 1), flush=True); return t, R

def src12(args):
    src, sid = args; t = tag(sid); gv, gt = L(f"{J}/cache/b9/gt_{t}_val.pkl"), L(f"{J}/cache/b9/gt_{t}_test.pkl"); bp = L(f"{J}/cache/b12/{src}_base_{t}.pkl")
    trajs = [({"STm": L(f)} if os.path.exists(f := f"{J}/cache/b12/B12{src}_{t}_seed{s}.pkl") else {}) for s in (0, 1, 2)]
    R = setting(gv, gt, bp["val"], bp["test"], trajs, lambda s, n, nv: draws(sid, s, n, "random", nv), seed_tag=1000 + sid)
    print("b12", src, t, flush=True); return f"{src}/{t}", R

def ext(sid):
    man = json.load(open(f"{J}/data/ext/manifest.json")); D = f"{J}/data/ext/{man[str(sid)]['dataset']}/s{sid}"
    gv = load_gt(sorted(glob.glob(f"{D}/val/images/*.jpg"))); gt = load_gt(sorted(glob.glob(f"{D}/test/images/*.jpg"))); b = L(f"{J}/cache/ext/base_s{sid}.pkl")
    trajs = [({"STm": L(f)} if os.path.exists(f := f"{J}/cache/ext/EXm_s{sid}_seed{s}.pkl") else {}) for s in (0, 1, 2)]
    R = setting(gv, gt, b["val"], b["test"], trajs, lambda s, n, nv: draws(sid, s, n, "random", nv), seed_tag=2000 + sid)
    R["dataset"] = man[str(sid)]["dataset"]; R["mount"] = man[str(sid)].get("mount"); print("ext", sid, flush=True); return str(sid), R

def mot(sid):
    D = f"{J}/data/mot/s{sid}"; gv = load_gt(sorted(glob.glob(f"{D}/val/images/*.jpg"))); gt = load_gt(sorted(glob.glob(f"{D}/test/images/*.jpg")))
    b = L(f"{J}/cache/mot/base_s{sid}.pkl")
    trajs = [({"STm": L(f)} if os.path.exists(f := f"{J}/cache/mot/EXm_s{sid}_seed{s}.pkl") else {}) for s in (0, 1, 2)]
    R = setting(gv, gt, b["val"], b["test"], trajs, lambda s, n, nv: draws(sid, s, n, "random", nv), seed_tag=3000 + sid)
    print("mot", sid, flush=True); return str(sid), R

def cityscapes(_=None):
    D = f"{J}/data/cityscapes"; C = f"{J}/cache/cityscapes"
    gv = load_gt(sorted(glob.glob(f"{D}/guard/images/*.png"))); gt = load_gt(sorted(glob.glob(f"{D}/test/images/*.png"))); b = L(f"{C}/base.pkl")
    trajs = []
    for s in (0, 1, 2):
        c = L(f"{C}/CSt055_seed{s}.pkl"); trajs.append({"STm": {"val": c["guard"], "test": c["test"]}})
    def idx_fn(s, n, nv):
        rng = np.random.default_rng([16, s]); return [rng.choice(nv, n, replace=False) for _ in range(50)]
    R = setting(gv, gt, b["guard"], b["test"], trajs, idx_fn, seed_tag=4000); print("cityscapes", flush=True); return R

def safe(fn):
    def w(a):
        try: return fn(a)
        except Exception as e:
            print("FAILED", fn.__name__, a, repr(e), flush=True); return None
    return w
def run_rec(a): return safe(rec23)(a)
def run_src(a): return safe(src12)(a)
def run_ext(a): return safe(ext)(a)
def run_mot(a): return safe(mot)(a)

if __name__ == "__main__":
    NW = int(sys.argv[1]) if len(sys.argv) > 1 else 12; out = {}
    SC = [s for s, *_ in scenarios()]
    with Pool(NW) as p: out["rec"] = dict(x for x in p.map(run_rec, SC) if x)
    json.dump(out, open(f"{J}/results/b18_rcguard.json", "w"), default=float)
    srcs = [s for s in ("v8s", "coco", "v8m") if glob.glob(f"{J}/cache/b12/B12{s}_*_seed0.pkl")]
    with Pool(NW) as p: out["b12"] = dict(x for x in p.map(run_src, [(s, sid) for s in srcs for sid in SC]) if x)
    man = json.load(open(f"{J}/data/ext/manifest.json"))
    with Pool(NW) as p: out["ext"] = dict(x for x in p.map(run_ext, sorted(int(k) for k in man)) if x)
    mids = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(f"{J}/data/mot/s*") if os.path.isdir(d))
    with Pool(NW) as p: out["mot"] = dict(x for x in p.map(run_mot, mids) if x)
    out["cityscapes"] = safe(cityscapes)(None)
    json.dump(out, open(f"{J}/results/b18_rcguard.json", "w"), default=float)
    print("B18_DONE", flush=True)
