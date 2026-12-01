"""Two further uses of the ten labelled frames of b19_fewshot.py:
  st    self-training with a fine-tuned teacher: the b19 'ft' model (theta0 fine-tuned on the guard's first draw of ten
        labelled validation frames) labels the pool by sliced inference (SAHI as for the urban teacher: 320-px tiles,
        overlap 0.2, full frame, NMS 0.5, conf floor 0.001), pseudo-labels at tau = 0.55; the student starts from the
        same fine-tuned model and trains on the pseudo-labelled pool plus the ten labelled frames, each repeated ten
        times (50 epochs, batch 16, final epoch; no labelled frames are left for choosing an epoch)
  ftp   time gap: theta0 fine-tuned on ten labelled frames drawn at random from the pool window (the first half of the
        recording, at least 20% of its length before the test window) instead of the validation window; same
        training as b19 'ft' (100 epochs, batch 8, final epoch)
Recording sid, seed s: the same ten validation frames as b19 (draws(sid, s, 10, "random", nv)[0]); pool frames for ftp
from np.random.default_rng([21, sid, s]) over the pool frames that have a label file. Test AP50 with the matcher of
b9_policy.py on the standard 640-px inference. Usage: b21_ftteacher.py teach <worker> <n_workers> | prep | train
<n_parallel> | eval; writes results/b21_ftteacher.json."""
import os, sys, glob, json, pickle, time, subprocess
import numpy as np
from PIL import Image
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
SC = [s for s, *_ in scenarios()]; PY = "/opt/conda/bin/python"; REP = 10; TAU = 0.55
F19 = f"{J}/data/fewshot"; R19 = f"{J}/runs_fewshot"; MAN19 = f"{F19}/manifest.json"
D = f"{J}/data/b21"; RUNS = f"{J}/runs_b21"; C = f"{J}/cache/b21"; MAN = f"{D}/manifest.json"
def lab(p): return p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
def link(src, dst):
    if not os.path.lexists(dst): os.symlink(os.path.realpath(src), dst)
def ft_weights(k): return f"{R19}/ft_{k}/weights/last.pt"

def teach(worker, nw):
    """sliced-inference detections of every b19 fine-tuned model on its recording's pool frames"""
    import cr_eval as E
    os.makedirs(C, exist_ok=True); man = json.load(open(MAN19))
    for i, k in enumerate(sorted(man)):
        if i % nw != worker or man[k]["people"] == 0: continue
        out = f"{C}/teacher_{k}.pkl"
        if os.path.exists(out): continue
        rec = E.gen_sahi(ft_weights(k), 320, img_dir=f"{sdir(man[k]['sid'], 'pool')}/images")
        pickle.dump(rec, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out); print("teach", k, len(rec), flush=True)
    print("B21_TEACH_DONE", worker, flush=True)

def prep():
    man19 = json.load(open(MAN19)); man = {}
    for k, v in sorted(man19.items()):
        sid, s = v["sid"], v["seed"]; t = tag(sid); vi = sorted(glob.glob(f"{sdir(sid, 'val')}/images/*.jpg"))
        sel = [vi[i] for i in v["idx"]]; m = {"sid": sid, "seed": s}
        # st: fine-tuned teacher's pseudo-labels on the pool, plus the ten labelled frames x10
        if v["people"] > 0:
            rec = pickle.load(open(f"{C}/teacher_{k}.pkl", "rb")); d = f"{D}/{k}/st"
            os.makedirs(f"{d}/images", exist_ok=True); os.makedirs(f"{d}/labels", exist_ok=True); nb = 0
            for r in rec:
                src = f"{sdir(sid, 'pool')}/images/{r['im']}"; link(src, f"{d}/images/{r['im']}")
                W, H = map(float, Image.open(src).size); B = r["det"][r["conf"] >= TAU]; nb += len(B)
                open(f"{d}/labels/{r['im'].rsplit('.', 1)[0]}.txt", "w").write("".join(
                    f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}\n" for b in B))
            for j, p in enumerate(sel):
                for r_ in range(REP): link(p, f"{d}/images/lab{j:02d}_{r_}.jpg"); link(lab(p), f"{d}/labels/lab{j:02d}_{r_}.txt")
            open(f"{D}/{k}/st.yaml", "w").write(f"path: {d}\ntrain: images\nval: images\nnames:\n  0: person\n")
            m["st_boxes_per_frame"] = nb / max(len(rec), 1); m["pool"] = len(rec)
        # ftp: ten labelled frames from the pool window
        pdir = sdir(sid, "pool_lab") if os.path.isdir(sdir(sid, "pool_lab")) else sdir(sid, "pool")
        pl = [p for p in sorted(glob.glob(f"{pdir}/images/*.jpg")) if os.path.exists(lab(p))]
        rng = np.random.default_rng([21, sid, s]); pick = [pl[i] for i in sorted(rng.choice(len(pl), min(10, len(pl)), replace=False))]
        d = f"{D}/{k}/ftp"; os.makedirs(f"{d}/images", exist_ok=True); os.makedirs(f"{d}/labels", exist_ok=True)
        for j, p in enumerate(pick): link(p, f"{d}/images/lab{j:02d}.jpg"); link(lab(p), f"{d}/labels/lab{j:02d}.txt")
        open(f"{D}/{k}/ftp.yaml", "w").write(f"path: {d}\ntrain: images\nval: images\nnames:\n  0: person\n")
        m["ftp_frames"] = [os.path.basename(p) for p in pick]; m["ftp_people"] = sum(sum(1 for l in open(lab(p)) if len(l.split()) == 5) for p in pick)
        man[k] = m; print("prep", k, {a: b for a, b in m.items() if a != "ftp_frames"}, flush=True)
    json.dump(man, open(MAN, "w"), indent=1)

def train(npar):
    man = json.load(open(MAN)); os.makedirs(RUNS, exist_ok=True); os.makedirs(f"{J}/logs", exist_ok=True); running = []
    jobs = [("ftp", k) for k, v in man.items() if v["ftp_people"] > 0] + [("st", k) for k, v in man.items() if "pool" in v]
    for kind, k in jobs:
        name = f"{kind}_{k}"
        if os.path.exists(f"{RUNS}/{name}/DONE"): continue
        while len([p for p in running if p.poll() is None]) >= npar: time.sleep(10)
        s = man[k]["seed"]; data = f"{D}/{k}/{kind}.yaml"
        if kind == "ftp":
            args = f"YOLO('{BASELINE}').train(data='{data}', epochs=100, imgsz=640, batch=8, workers=2, cache='ram'"
        else:
            args = f"YOLO('{ft_weights(k)}').train(data='{data}', epochs=50, imgsz=640, batch=16, workers=4, cache='ram'"
        code = (f"from ultralytics import YOLO; {args}, device='cuda:0', project='{RUNS}', name='{name}', exist_ok=True, "
                f"seed={s}, plots=False, val=False); open('{RUNS}/{name}/DONE','w').write('ok')")
        running.append(subprocess.Popen([PY, "-c", code], stdout=open(f"{J}/logs/b21_{name}.log", "w"), stderr=subprocess.STDOUT, cwd=J))
        print("launched", name, flush=True)
    for p in running: p.wait()
    print("B21_TRAIN_DONE", flush=True)

def evaluate():
    from ultralytics import YOLO
    from selection_study_helpers import predict
    man = json.load(open(MAN)); out = {}
    for sid in SC:
        t = tag(sid); gt = L(f"{J}/cache/b9/gt_{t}_test.pkl"); nt = len(gt)
        ps = sorted(glob.glob(f"{sdir(sid, 'test')}/images/*.jpg")); arr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1] for p in ps]
        assert len(arr) == nt
        base = ap_idx(*fmatch(gt, L(f"{J}/cache/b6/baseline_{t}.pkl")["test"]), np.arange(nt)); R = {"base": base, "seeds": []}
        for s in (0, 1, 2):
            k = f"{t}_s{s}"; m = man[k]; o = {"ftp_people": m["ftp_people"], "st_boxes_per_frame": m.get("st_boxes_per_frame")}
            for kind in ("ftp", "st"):
                run = f"{RUNS}/{kind}_{k}"
                if kind == "ftp" and m["ftp_people"] == 0: o[kind] = base; continue
                if kind == "st" and "pool" not in m: o[kind] = None; continue
                if not os.path.exists(f"{run}/DONE"): o[kind] = None; continue
                o[kind] = ap_idx(*fmatch(gt, predict(YOLO(f"{run}/weights/last.pt"), arr)), np.arange(nt))
            R["seeds"].append(o)
        out[t] = R; print("eval", t, round(base, 1), [{a: (round(b, 1) if isinstance(b, float) else b) for a, b in x.items()} for x in R["seeds"]], flush=True)
    json.dump(out, open(f"{J}/results/b21_ftteacher.json", "w"), indent=1, default=float)
    print("B21_EVAL_DONE", flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "teach": teach(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "prep": prep()
    elif step == "train": train(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif step == "eval": evaluate()
