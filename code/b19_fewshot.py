"""Few-label training baselines: the n = 10 labelled validation frames of the guard are used for training instead of for
selection. For recording sid and seed s, the frames are the first of the guard's draws for that seed,
draws(sid, s, 10, "random", nv)[0], so the guard can be compared on the same frames.
  ft    theta0 fine-tuned on the ten frames (100 epochs, batch 8, default augmentation, no validation, final epoch);
        if the frames contain no person, theta0 is kept, as the guard does
  stl   the self-training student (COCO YOLOv8n on the tau = 0.55 pseudo-labels of the pool, 50 epochs, batch 16, final
        epoch) with the ten labelled frames added to the pool, each repeated ten times
Test AP50 with the matcher of b9_policy.py; the guard, the bootstrap-filtered guard (paired, alpha = 0.1) and theta0 on the same draw come from
results/b18_rcguard.json. Usage: b19_fewshot.py prep | train <n_parallel> | eval; writes results/b19_fewshot.json."""
import os, sys, glob, json, pickle, time, subprocess
import numpy as np
from PIL import Image
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, draws, L
def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
SC = [s for s, *_ in scenarios()]; PY = "/opt/conda/bin/python"; REP = 10
F = f"{J}/data/fewshot"; RUNS = f"{J}/runs_fewshot"; MAN = f"{F}/manifest.json"

def link(src, dst):
    if not os.path.lexists(dst): os.symlink(os.path.realpath(src), dst)

def prep():
    man = {}
    for sid in SC:
        t = tag(sid); vi = sorted(glob.glob(f"{sdir(sid, 'val')}/images/*.jpg")); nv = len(vi)
        lab = lambda p: p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        pool = [l.split(":", 1)[1].strip() for l in open(f"{J}/data/flc/{t}_t055.yaml") if l.startswith("path:")][0]   # pseudo-labelled pool of the main students
        assert glob.glob(f"{pool}/images/*.jpg"), f"no pseudo-labelled pool at {pool}"
        for s in (0, 1, 2):
            idx = [int(i) for i in draws(sid, s, 10, "random", nv)[0]]; sel = [vi[i] for i in idx]
            npers = sum(sum(1 for l in open(lab(p)) if len(l.split()) == 5) for p in sel)
            d = f"{F}/{t}_s{s}"
            for sub in ("ft", "stl"):
                os.makedirs(f"{d}/{sub}/images", exist_ok=True); os.makedirs(f"{d}/{sub}/labels", exist_ok=True)
            for k, p in enumerate(sel):
                link(p, f"{d}/ft/images/lab{k:02d}.jpg"); link(lab(p), f"{d}/ft/labels/lab{k:02d}.txt")
                for r in range(REP):
                    link(p, f"{d}/stl/images/lab{k:02d}_{r}.jpg"); link(lab(p), f"{d}/stl/labels/lab{k:02d}_{r}.txt")
            for p in sorted(glob.glob(f"{pool}/images/*.jpg")):
                b = os.path.basename(p); link(p, f"{d}/stl/images/{b}")
                lf = f"{pool}/labels/{b.rsplit('.', 1)[0]}.txt"
                if os.path.exists(lf): link(lf, f"{d}/stl/labels/{b.rsplit('.', 1)[0]}.txt")
            for sub in ("ft", "stl"):
                open(f"{d}/{sub}.yaml", "w").write(f"path: {d}/{sub}\ntrain: images\nval: images\nnames:\n  0: person\n")
            man[f"{t}_s{s}"] = {"sid": sid, "seed": s, "idx": idx, "people": npers, "pool": len(glob.glob(f"{pool}/images/*.jpg"))}
        print("prep", t, [man[f"{t}_s{s}"]["people"] for s in (0, 1, 2)], flush=True)
    json.dump(man, open(MAN, "w"), indent=1)

def train(npar):
    man = json.load(open(MAN)); os.makedirs(RUNS, exist_ok=True); os.makedirs(f"{J}/logs", exist_ok=True); running = []
    jobs = [("ft", k) for k, v in man.items() if v["people"] > 0] + [("stl", k) for k in man]
    for kind, k in jobs:
        name = f"{kind}_{k}"
        if os.path.exists(f"{RUNS}/{name}/DONE"): continue
        while len([p for p in running if p.poll() is None]) >= npar: time.sleep(10)
        s = man[k]["seed"]; data = f"{F}/{k}/{kind}.yaml"
        if kind == "ft":
            args = f"YOLO('{BASELINE}').train(data='{data}', epochs=100, imgsz=640, batch=8, workers=2, cache='ram'"
        else:
            args = f"YOLO('{COCO_N}').train(data='{data}', epochs=50, imgsz=640, batch=16, workers=4, cache='ram'"
        code = (f"from ultralytics import YOLO; {args}, device='cuda:0', project='{RUNS}', name='{name}', exist_ok=True, "
                f"seed={s}, plots=False, val=False); open('{RUNS}/{name}/DONE','w').write('ok')")
        running.append(subprocess.Popen([PY, "-c", code], stdout=open(f"{J}/logs/b19_{name}.log", "w"), stderr=subprocess.STDOUT, cwd=J))
        print("launched", name, flush=True)
    for p in running: p.wait()
    print("B19_TRAIN_DONE", flush=True)

def evaluate():
    from ultralytics import YOLO
    from selection_study_helpers import predict
    man = json.load(open(MAN)); RC = json.load(open(f"{J}/results/b18_rcguard.json"))["rec"]; out = {}
    for sid in SC:
        t = tag(sid); gt = L(f"{J}/cache/b9/gt_{t}_test.pkl"); nt = len(gt)
        ps = sorted(glob.glob(f"{sdir(sid, 'test')}/images/*.jpg")); arr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1] for p in ps]
        assert len(arr) == nt
        base = ap_idx(*fmatch(gt, L(f"{J}/cache/b6/baseline_{t}.pkl")["test"]), np.arange(nt)); R = {"base": base, "seeds": []}
        for s in (0, 1, 2):
            k = f"{t}_s{s}"; m = man[k]; o = {"people": m["people"]}
            rc = RC[t]["seeds"][s]["M_n10"][0]
            o["guard"] = rc["guard"][0]; o["rc"] = rc["paired0.1"][0]
            for kind in ("ft", "stl"):
                run = f"{RUNS}/{kind}_{k}"
                if kind == "ft" and m["people"] == 0: o[kind] = base; continue
                if not os.path.exists(f"{run}/DONE"): o[kind] = None; continue
                o[kind] = ap_idx(*fmatch(gt, predict(YOLO(f"{run}/weights/last.pt"), arr)), np.arange(nt))
            R["seeds"].append(o)
        out[t] = R; print("eval", t, round(base, 1), [{k_: (round(v_, 1) if isinstance(v_, float) else v_) for k_, v_ in x.items()} for x in R["seeds"]], flush=True)
    json.dump(out, open(f"{J}/results/b19_fewshot.json", "w"), indent=1, default=float)
    print("B19_EVAL_DONE", flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "train": train(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif step == "eval": evaluate()
