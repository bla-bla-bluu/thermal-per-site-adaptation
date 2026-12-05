"""The cross-fitted interpolation check of b25_flix.py on the frames chosen by the spread rule of b28_select.py. The ten
frames (in time order) are split into two halves of alternating frames, so that each half spans the footage; theta0 is
fine-tuned on each half with the recipe of b28, and the weight lam of (1 - lam) theta0 + lam theta_spread is chosen by
the cross-fitted AP50 on the other half (lam in 0, 0.25, 0.5, 0.75, 1; ties to the larger), exactly as in b25.
Usage: b29_spreadflix.py prep | run <max_parallel> | job <name> | eval; writes results/b29_spreadflix.json."""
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

D = f"{J}/data/b29"; RUNS = f"{J}/runs_b29"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"; LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)

def frames(g, sid):
    return sorted(glob.glob(f"{B28.D}/spread_{g}_{sid}/images/*"))          # lab00 ... lab09, in time order

def prep():
    os.makedirs(D, exist_ok=True); man28 = json.load(open(B28.MAN)); man = {}
    for n, m in man28.items():
        if m["rule"] != "spread" or m["people"] == 0: continue
        g, sid, s = m["g"], m["sid"], m["seed"]; V = frames(g, sid)
        for k in (0, 1):
            tr = [p for i, p in enumerate(V) if i % 2 != k]                 # trained on one half, scored on the other
            if B22.npeople(tr) == 0: continue
            y = B25.mkdir_frames(f"{D}/{g}_{sid}/cf{k}", tr)
            man[f"cf{k}_{g}_{sid}_s{s}"] = dict(m, data=y, kind="cf")
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B29_PREP_DONE", len(man), flush=True)

def job(n):
    import b28_select
    b28_select.MAN = MAN; b28_select.RUNS = RUNS; b28_select.job(n)

def run(npar):
    import b28_select
    b28_select.MAN = MAN; b28_select.RUNS = RUNS; b28_select.LOGS = LOGS
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); man = json.load(open(MAN)); done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")
    pend = [n for n in man if not done(n)]; running = []; tries = {}
    print(time.strftime("%H:%M:%S"), "pending", len(pend), flush=True)
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, n in enumerate(pend):
            if len(running) >= npar: break
            p = gpu_gate.try_launch([B22.PY, os.path.abspath(__file__), "job", n], f"{LOGS}/b29_{n}.log", man[n]["need"], settle=15)
            if p is None: continue
            running.append((p, n)); pend.pop(i); tries[n] = tries.get(n, 0) + 1; print(time.strftime("%H:%M:%S"), "launched", n, flush=True); break
        time.sleep(5)
        for p, n in list(running):
            if p.poll() is not None and not done(n):
                print(time.strftime("%H:%M:%S"), "FAILED", n, p.returncode, flush=True); running.remove((p, n))
                if tries[n] < 3: pend.append(n)
    print("B29_RUN_DONE", flush=True)

def evaluate():
    from ultralytics import YOLO
    man = json.load(open(MAN)); man28 = json.load(open(B28.MAN)); T28 = json.load(open(f"{J}/results/b28_test.json"))
    out_f = f"{J}/results/b29_spreadflix.json"; out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    for g, sid, cand, test, sz in B28.items():
        V = frames(g, sid)
        if not V: continue
        gV = load_gt(V); AV = B27.load_arr(V); src0, srcI = B24.SRCW[g], B25.src_interp(g)
        p0V = B27.pred(YOLO(src0), AV, sz, B22.CLS.get(g)); At = None
        for s in (0, 1, 2):
            k_ = f"{g}_{sid}_s{s}"; n28 = f"spread_{k_}"
            if k_ in out or n28 not in man28: continue
            if man28[n28]["people"] == 0: continue
            P = {lam: [None] * len(V) for lam in LAMS}
            for k in (0, 1):
                f = [i for i in range(len(V)) if i % 2 == k]; n = f"cf{k}_{k_}"
                fm = YOLO(f"{RUNS}/{n}/weights/last.pt") if n in man else None
                for lam in LAMS:
                    pr = [p0V[i] for i in f] if (lam == 0.0 or fm is None) else B27.pred(B27.interp_model(srcI, fm, lam), [AV[i] for i in f], sz)
                    for i, x in zip(f, pr): P[lam][i] = x
            S = {lam: ap_idx(*fmatch(gV, P[lam]), np.arange(len(V))) for lam in LAMS}
            lam_ = max(LAMS, key=lambda l: (round(S[l], 6), l))
            if At is None:
                At = B27.load_arr(test)
                gt = L(f"{J}/cache/b9/gt_{B22.tag(sid)}_test.pkl") if g in ("nano", "v8s", "v8m", "coco") else load_gt(test)
            Tt = {1.0: T28[k_]["spread"]}
            ft = YOLO(f"{B28.RUNS}/{n28}/weights/last.pt")
            for lam in (0.25, 0.5, 0.75): Tt[lam] = ap_idx(*fmatch(gt, B27.pred(B27.interp_model(srcI, ft, lam), At, sz)), np.arange(len(gt)))
            o = {"g": g, "sid": sid, "seed": s, "S": {str(l): v for l, v in S.items()}, "lam": lam_, "test": {str(l): v for l, v in Tt.items()}}
            o["sflix"] = Tt.get(lam_) if lam_ > 0 else None                  # lam = 0: the source detector (b25_flix.json base)
            out[k_] = o; print("eval", k_, "S", {l: round(v, 1) for l, v in S.items()}, "lam", lam_, "test", {l: round(v, 1) for l, v in Tt.items()}, flush=True)
            json.dump(out, open(out_f + ".tmp", "w"), indent=1, default=float); os.replace(out_f + ".tmp", out_f)
    print("B29_EVAL_DONE", len(out), flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif step == "job": job(sys.argv[2])
    elif step == "eval": evaluate()
