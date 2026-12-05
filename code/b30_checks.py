"""Two checks asked for in review, on the 23 recordings with the LLVIP YOLOv8-Nano:
  split  stability of the FLIX choice: three further random two-fold partitions of the same ten labelled frames
         (default_rng([31 + r, sid, s]), r = 1, 2, 3); for each, the two fold models are trained with the recipe of b25,
         the cross-fitted score S(lam) is computed and lam* chosen as in b25; the test AP50 of the deployed model for each
         lam comes from results/b25_flix.json, so no further test inference is needed
  traj   fine-tuning trajectory: theta0 fine-tuned on the ten spread frames of b28 (seed 0) with checkpoints every ten
         epochs; test AP50 of epochs 10, 20, ..., 100
Usage: b30_checks.py prep | run <max_parallel> | job <name> | eval; writes results/b30_checks.json."""
import os, sys, glob, json, time
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
import b22_fewlabel_all as B22
import b24_fewlabel_checks as B24
import b25_flix as B25
import b27_flix2 as B27
import b28_select as B28
from selection_study_helpers import load_gt

D = f"{J}/data/b30"; RUNS = f"{J}/runs_b30"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"; NR = 3; LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)

def folds_r(sid, s, n, r):
    perm = np.random.default_rng([31 + r, sid, s]).permutation(n); return [sorted(int(i) for i in perm[k::2]) for k in range(2)]

def prep():
    os.makedirs(D, exist_ok=True); man = {}
    for g, sid, s, V, people, sz, test in B25.items24():
        if g != "nano" or people == 0: continue
        for r in range(1, NR + 1):
            for k, f in enumerate(folds_r(sid, s, len(V), r)):
                tr = [p for i, p in enumerate(V) if i not in f]
                if B22.npeople(tr) == 0: continue
                y = B25.mkdir_frames(f"{D}/nano_{sid}_s{s}/r{r}cf{k}", tr)
                man[f"r{r}cf{k}_nano_{sid}_s{s}"] = dict(g=g, sid=sid, seed=s, imgsz=sz, data=y, init=BASELINE, need=2.5, kind="split")
    man28 = json.load(open(B28.MAN))
    for n, m in man28.items():
        if m["rule"] == "spread" and m["g"] == "nano" and m["seed"] == 0 and m["people"] > 0:
            man[f"traj_nano_{m['sid']}"] = dict(m, kind="traj")
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B30_PREP_DONE", len(man), flush=True)

def job(n):
    from ultralytics import YOLO
    m = json.load(open(MAN))[n]; kw = {"save_period": 10} if m["kind"] == "traj" else {}
    YOLO(m["init"]).train(data=m["data"], epochs=100, imgsz=m["imgsz"], batch=8, workers=2, cache="ram", device="cuda:0", project=RUNS,
                          name=n, exist_ok=True, seed=m["seed"], plots=False, val=False, **kw)
    open(f"{RUNS}/{n}/DONE", "w").write("ok")

def run(npar):
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); man = json.load(open(MAN)); done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")
    pend = sorted([n for n in man if not done(n)], key=lambda n: man[n]["kind"] != "traj"); running = []; tries = {}
    print(time.strftime("%H:%M:%S"), "pending", len(pend), flush=True)
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, n in enumerate(pend):
            if len(running) >= npar: break
            p = gpu_gate.try_launch([B22.PY, os.path.abspath(__file__), "job", n], f"{LOGS}/b30_{n}.log", man[n]["need"], settle=15)
            if p is None: continue
            running.append((p, n)); pend.pop(i); tries[n] = tries.get(n, 0) + 1; print(time.strftime("%H:%M:%S"), "launched", n, flush=True); break
        time.sleep(5)
        for p, n in list(running):
            if p.poll() is not None and not done(n):
                print(time.strftime("%H:%M:%S"), "FAILED", n, p.returncode, flush=True); running.remove((p, n))
                if tries[n] < 3: pend.append(n)
    print("B30_RUN_DONE", flush=True)

def evaluate():
    from ultralytics import YOLO
    man = json.load(open(MAN)); F = json.load(open(f"{J}/results/b25_flix.json")); out = {"split": {}, "traj": {}}
    for g, sid, s, V, people, sz, test in B25.items24():
        if g != "nano" or people == 0: continue
        k_ = f"nano_{sid}_s{s}"; gV = load_gt(V); AV = B27.load_arr(V); p0V = B27.pred(YOLO(BASELINE), AV, sz); res = []
        for r in range(1, NR + 1):
            P = {lam: [None] * len(V) for lam in LAMS}
            for k, f in enumerate(folds_r(sid, s, len(V), r)):
                n = f"r{r}cf{k}_{k_}"; fm = YOLO(f"{RUNS}/{n}/weights/last.pt") if n in man else None
                for lam in LAMS:
                    pr = [p0V[i] for i in f] if (lam == 0.0 or fm is None) else B27.pred(B27.interp_model(BASELINE, fm, lam), [AV[i] for i in f], sz)
                    for i, x in zip(f, pr): P[lam][i] = x
            S = {lam: ap_idx(*fmatch(gV, P[lam]), np.arange(len(V))) for lam in LAMS}
            lam_ = max(LAMS, key=lambda l: (round(S[l], 6), l))
            res.append({"S": {str(l): v for l, v in S.items()}, "lam": lam_, "test": F[k_]["base"] if lam_ == 0 else F[k_]["test"][str(lam_)]})
        out["split"][k_] = {"lam0": F[k_]["lam"], "test0": F[k_]["flix"], "repeats": res}
        print("split", k_, F[k_]["lam"], [x["lam"] for x in res], flush=True)
    for n, m in man.items():
        if m["kind"] != "traj": continue
        sid = m["sid"]; t = B22.tag(sid); gt = L(f"{J}/cache/b9/gt_{t}_test.pkl"); test = sorted(glob.glob(f"{sdir(sid, 'test')}/images/*.jpg")); A = B27.load_arr(test)
        ep = {}
        for e in range(10, 101, 10):
            w = f"{RUNS}/{n}/weights/epoch{e}.pt" if e < 100 else f"{RUNS}/{n}/weights/last.pt"
            if os.path.exists(w): ep[e] = ap_idx(*fmatch(gt, B27.pred(YOLO(w), A, 640)), np.arange(len(gt)))
        out["traj"][t] = ep; print("traj", t, {e: round(v, 1) for e, v in ep.items()}, flush=True)
    json.dump(out, open(f"{J}/results/b30_checks.json", "w"), indent=1, default=float); print("B30_EVAL_DONE", flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif step == "job": job(sys.argv[2])
    elif step == "eval": evaluate()
