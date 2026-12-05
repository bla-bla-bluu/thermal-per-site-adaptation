"""Which ten frames to label. The candidates are the labelled frames of the pool and validation windows (everything
before the gap window, in time order); two rules fixed in advance choose ten of them from unlabelled information only,
and the source detector is fine-tuned on them with the recipe of b19/b22/b25 (100 epochs, batch 8, final epoch; COCO
sources start from the person-only detector of b25):
  spread   the candidates are cut into ten equal parts in time and the middle frame of each part is labelled
  busy     in each of the ten parts, the frame with the most source-detector boxes scoring at least 0.25 (ties: the frame
           nearest the middle of the part), so that labels fall on frames that probably show people
Both rules leave the gap window untouched, so it serves to compare them, with random frames of the validation window
(b19/b22/b25 'ft') and random frames of the pool window ('ftp'), before the test window is scored once.
Cityscapes has no time order and is not included. Usage: b28_select.py prep | run <max_parallel> | job <name> |
eval gap|test; writes results/b28_gap.json or results/b28_test.json."""
import os, sys, glob, json, time
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
import b22_fewlabel_all as B22
import b24_fewlabel_checks as B24
import b25_flix as B25
import b27_flix2 as B27
from selection_study_helpers import load_gt

D = f"{J}/data/b28"; RUNS = f"{J}/runs_b28"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"; NL = 10; RULES = ("spread", "busy")

def items():
    """(group, sid, candidate frames in time order, test frames, input size)"""
    out = []
    for g, sid, src, val, pool, plab, test, sz in B24.items():
        if g == "cs": continue
        if g == "nano":
            pdir = sdir(sid, "pool_lab") if os.path.isdir(sdir(sid, "pool_lab")) else sdir(sid, "pool")
            plab = [p for p in B22.imgs(f"{pdir}/images") if os.path.exists(B22.lab(p))]
        cand = sorted(plab or [], key=os.path.basename) + sorted([p for p in val if os.path.exists(B22.lab(p))], key=os.path.basename)
        out.append((g, sid, cand, test, sz))
    return out

def choose(cand, counts):
    parts = np.array_split(np.arange(len(cand)), NL); sp, bu = [], []
    for p in parts:
        if len(p) == 0: continue
        mid = p[len(p) // 2]; sp.append(int(mid))
        bu.append(int(max(p, key=lambda i: (counts[i], -abs(i - mid)))))
    return sp, bu

def prep():
    from ultralytics import YOLO
    os.makedirs(D, exist_ok=True); man = {}; srcs = {}
    for g, sid, cand, test, sz in items():
        if len(cand) < NL: continue
        key = B24.SRCW[g]
        if key not in srcs: srcs[key] = YOLO(key)
        P = B27.pred(srcs[key], B27.load_arr(cand), sz, B22.CLS.get(g)); counts = [int((c >= 0.25).sum()) for _, c in P]
        sp, bu = choose(cand, counts)
        for rule, idx in (("spread", sp), ("busy", bu)):
            sel = [cand[i] for i in idx]; d = f"{D}/{rule}_{g}_{sid}"; ppl = B22.npeople(sel)
            y = B25.mkdir_frames(d, sel)
            for s in (0, 1, 2):
                man[f"{rule}_{g}_{sid}_s{s}"] = dict(rule=rule, g=g, sid=sid, seed=s, imgsz=sz, data=y, people=ppl, idx=idx,
                                                   init=B25.src_interp(g), need=B22.NEED.get(g, 2.5), frames=[os.path.basename(p) for p in sel])
        print("prep", g, sid, len(cand), "spread people", B22.npeople([cand[i] for i in sp]), "busy people", B22.npeople([cand[i] for i in bu]), flush=True)
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B28_PREP_DONE", len(man), flush=True)

def job(n):
    from ultralytics import YOLO
    m = json.load(open(MAN))[n]; kw = {}
    if m["g"] in B25.COCO:
        from ultralytics.models.yolo.detect import DetectionTrainer
        class KeepTrainer(DetectionTrainer):
            def get_model(self, cfg=None, weights=None, verbose=True): return weights
        kw["trainer"] = KeepTrainer
    YOLO(m["init"]).train(data=m["data"], epochs=100, imgsz=m["imgsz"], batch=8, workers=2, cache="ram", device="cuda:0", project=RUNS,
                          name=n, exist_ok=True, seed=m["seed"], plots=False, val=False, **kw)
    open(f"{RUNS}/{n}/DONE", "w").write("ok")

def run(npar):
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True); man = json.load(open(MAN))
    done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")
    pend = [n for n, m in man.items() if m["people"] > 0 and not done(n)]; running = []; tries = {}
    print(time.strftime("%H:%M:%S"), "pending", len(pend), flush=True)
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, n in enumerate(pend):
            if len(running) >= npar: break
            p = gpu_gate.try_launch([B22.PY, os.path.abspath(__file__), "job", n], f"{LOGS}/b28_{n}.log", man[n]["need"], settle=15)
            if p is None: continue
            running.append((p, n)); pend.pop(i); tries[n] = tries.get(n, 0) + 1; print(time.strftime("%H:%M:%S"), "launched", n, flush=True); break
        time.sleep(5)
        for p, n in list(running):
            if p.poll() is not None and not done(n):
                print(time.strftime("%H:%M:%S"), "FAILED", n, p.returncode, flush=True); running.remove((p, n))
                if tries[n] < 3: pend.append(n)
    print("B28_RUN_DONE", flush=True)

def ftp_weights(g, sid, s):
    if g == "nano": return f"{J}/runs_b21/ftp_{B22.tag(sid)}_s{s}/weights/last.pt"
    if g in B25.COCO: return f"{B25.RUNS}/ftp_{g}_{sid}_s{s}/weights/last.pt"
    return f"{B22.RUNS}/ftp_{g}_{sid}_s{s}/weights/last.pt"

def evaluate(split):
    """AP50 on the gap window (development) or the test window of the two rules; on the gap window also of fine-tuning on
    random pool frames (ftp), so that every method of the comparison is measured on the same frames"""
    from ultralytics import YOLO
    man = json.load(open(MAN)); out_f = f"{J}/results/b28_{split}.json"; out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    for g, sid, cand, test, sz in items():
        frames = B27.gap_paths(g, sid) if split == "gap" else test
        if not frames: continue
        if split == "test" and g in ("nano", "v8s", "v8m", "coco"): gt = L(f"{J}/cache/b9/gt_{B22.tag(sid)}_test.pkl")
        else: gt = load_gt(frames)
        A = B27.load_arr(frames); idx = np.arange(len(gt))
        for s in (0, 1, 2):
            k_ = f"{g}_{sid}_s{s}"
            if k_ in out: continue
            o = {"g": g, "sid": sid, "seed": s, "n": len(frames)}
            if split == "gap":
                o["base"] = ap_idx(*fmatch(gt, B27.pred(YOLO(B24.SRCW[g]), A, sz, B22.CLS.get(g))), idx)
                w = ftp_weights(g, sid, s); o["ftp"] = ap_idx(*fmatch(gt, B27.pred(YOLO(w), A, sz)), idx) if os.path.exists(w) else None
            for rule in RULES:
                n = f"{rule}_{k_}"
                if n not in man: continue
                if man[n]["people"] == 0: o[rule] = o.get("base"); continue
                if not os.path.exists(f"{RUNS}/{n}/DONE"): o[rule] = None; continue
                o[rule] = ap_idx(*fmatch(gt, B27.pred(YOLO(f"{RUNS}/{n}/weights/last.pt"), A, sz)), idx)
            out[k_] = o; print("eval", split, k_, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in o.items()}, flush=True)
            json.dump(out, open(out_f + ".tmp", "w"), indent=1, default=float); os.replace(out_f + ".tmp", out_f)
    print("B28_EVAL_DONE", split, len(out), flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif step == "job": job(sys.argv[2])
    elif step == "eval": evaluate(sys.argv[2])
