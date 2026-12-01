"""Two checks of few-label fine-tuning with the recipe of b19/b22 left unchanged:
  hd    head-only fine-tuning (as in few-shot detection, Wang et al., ICML 2020): the source detector is fine-tuned on the
        same ten frames as b22 'ft' (first draw per seed) with every layer before the detection head frozen (freeze=22);
        100 epochs, batch 8, final epoch; every setting of b22 and the 23 recordings with the LLVIP YOLOv8-Nano ('nano')
  dr    variation over the labelled frames: theta0 fine-tuned as b19 'ft' on draws 1 to 4 of the guard's 50 draws of ten
        validation frames (draw 0 is b19), 23 recordings with the LLVIP YOLOv8-Nano; s101 has one draw (six frames) only
If the frames show no person, the source detector is kept. Test AP50 with the matcher of b9_policy.py; the guard on the
same draw comes from results/b18_rcguard.json. Runs start through gpu_gate.
Usage: b24_fewlabel_checks.py prep | run <max_parallel> | job <name> | eval; writes results/b24_fewlabel_checks.json."""
import os, sys, glob, json, time
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, draws, L
import b22_fewlabel_all as B22
from selection_study_helpers import load_gt

D = f"{J}/data/b24"; RUNS = f"{J}/runs_b24"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"
SRCW = dict(B22.SRCW, nano=BASELINE); ND = 4; FREEZE = 22

def items():
    out = [("nano", sid, "nano", B22.imgs(f"{sdir(sid, 'val')}/images"), None, None, B22.imgs(f"{sdir(sid, 'test')}/images"), 640)
           for sid, *_ in scenarios()]
    return out + B22.items()

def prep():
    os.makedirs(D, exist_ok=True); man = {}
    for g, sid, src, val, pool, plab, test, sz in items():
        nv = len(val)
        for s in (0, 1, 2):
            if g == "cs": dl = [np.random.default_rng([16, s]).choice(nv, 10, replace=False)]
            else: dl = draws(sid, s, 10, "random", nv)
            jobs = [("hd", 0)] + ([("dr", j) for j in range(1, min(ND, len(dl) - 1) + 1)] if g == "nano" else [])
            for kind, j in jobs:
                sel = [val[int(i)] for i in dl[j]]; n = f"{kind}{j}_{g}_{sid}_s{s}"; d = f"{D}/{n}"
                os.makedirs(f"{d}/images", exist_ok=True); os.makedirs(f"{d}/labels", exist_ok=True)
                for k, p in enumerate(sel):
                    B22.link(p, f"{d}/images/lab{k:02d}{os.path.splitext(p)[1]}"); B22.link(B22.lab(p), f"{d}/labels/lab{k:02d}.txt")
                open(f"{d}/data.yaml", "w").write(f"path: {d}\ntrain: images\nval: images\nnames:\n  0: person\n")
                man[n] = {"kind": kind, "draw": j, "group": g, "sid": sid, "seed": s, "src": src, "imgsz": sz,
                          "idx": [int(i) for i in dl[j]], "people": B22.npeople(sel)}
        print("prep", g, sid, flush=True)
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B24_PREP_DONE", len(man), flush=True)

def job(n):
    from ultralytics import YOLO
    m = json.load(open(MAN))[n]; d = f"{D}/{n}"
    kw = {"freeze": FREEZE} if m["kind"] == "hd" else {}
    YOLO(SRCW[m["src"]]).train(data=f"{d}/data.yaml", epochs=100, imgsz=m["imgsz"], batch=8, workers=2,
                               cache=False if m["group"] == "cs" else "ram", device="cuda:0", project=RUNS, name=n,
                               exist_ok=True, seed=m["seed"], plots=False, val=False, **kw)
    open(f"{RUNS}/{n}/DONE", "w").write("ok")

def run(npar):
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    man = json.load(open(MAN)); order = {"nano": 0, "coco": 1, "v8s": 2, "ext": 3, "mot": 4, "v8m": 5, "cs": 6}
    pend = sorted([n for n, m in man.items() if m["people"] > 0 and not os.path.exists(f"{RUNS}/{n}/DONE")],
                  key=lambda n: (man[n]["kind"] != "dr", order[man[n]["group"]]))
    running = []; tries = {}
    print(time.strftime("%H:%M:%S"), "pending", len(pend), flush=True)
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, n in enumerate(pend):
            if len(running) >= npar: break
            p = gpu_gate.try_launch([B22.PY, os.path.abspath(__file__), "job", n], f"{LOGS}/b24_{n}.log",
                                    B22.NEED.get(man[n]["group"], 2.5), settle=15)
            if p is None: continue
            running.append((p, n)); pend.pop(i); tries[n] = tries.get(n, 0) + 1
            print(time.strftime("%H:%M:%S"), "launched", n, flush=True); break
        time.sleep(5)
        for p, n in list(running):
            if p.poll() is not None and not os.path.exists(f"{RUNS}/{n}/DONE"):
                print(time.strftime("%H:%M:%S"), "FAILED", n, p.returncode, flush=True)
                running.remove((p, n))
                if tries[n] < 3: pend.append(n)
    print("B24_RUN_DONE", flush=True)

def evaluate():
    from ultralytics import YOLO
    man = json.load(open(MAN)); RC = json.load(open(f"{J}/results/b18_rcguard.json")); B = json.load(open(f"{J}/results/b22_fewlabel_all.json"))
    out_f = f"{J}/results/b24_fewlabel_checks.json"; out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    tests = {}
    for g, sid, src, val, pool, plab, test, sz in items():
        tests[(g, sid)] = (test, sz)
    for n, m in sorted(man.items()):
        if n in out: continue
        g, sid, s = m["group"], m["sid"], m["seed"]; test, sz = tests[(g, sid)]; t = B22.tag(sid)
        if g in ("nano", "v8s", "v8m", "coco"): gt = L(f"{J}/cache/b9/gt_{t}_test.pkl")
        else: gt = load_gt(test)
        nt = len(gt)
        if g == "nano":
            base = ap_idx(*fmatch(gt, L(f"{J}/cache/b6/baseline_{t}.pkl")["test"]), np.arange(nt)); rc = RC["rec"][t]
        else:
            base = B[f"{g}/{sid}"]["base"]
            rc = {"v8s": RC["b12"].get(f"v8s/{t}"), "v8m": RC["b12"].get(f"v8m/{t}"), "coco": RC["b12"].get(f"coco/{t}"),
                  "ext": RC["ext"].get(str(sid)), "mot": RC["mot"].get(str(sid)), "cs": RC["cityscapes"]}[g]
        o = {"kind": m["kind"], "draw": m["draw"], "group": g, "sid": sid, "seed": s, "people": m["people"], "base": base}
        if rc and len(rc["seeds"]) == 3: o["guard"] = rc["seeds"][s]["M_n10"][0]["guard"][m["draw"]]
        if m["people"] == 0: o["ap"] = base
        elif os.path.exists(f"{RUNS}/{n}/DONE"):
            o["ap"] = ap_idx(*fmatch(gt, B22.predict(YOLO(f"{RUNS}/{n}/weights/last.pt"), test, sz)), np.arange(nt))
        else: continue
        out[n] = o; print("eval", n, round(base, 1), round(o["ap"], 1), round(o.get("guard", float("nan")), 1), flush=True)
        json.dump(out, open(out_f + ".tmp", "w"), indent=1, default=float); os.replace(out_f + ".tmp", out_f)
    print("B24_EVAL_DONE", len(out), flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif step == "job": job(sys.argv[2])
    elif step == "eval": evaluate()
