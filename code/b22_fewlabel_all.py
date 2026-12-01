"""Few-label methods of b19_fewshot.py and b21_ftteacher.py in every setting.
Settings: the 23 recordings with the other source detectors (YOLOv8-Small and YOLOv8-Medium trained on LLVIP, the COCO
YOLOv8-Nano, person class), the external thermal sets of data/ext (CAMEL, BIRDSAI, OSU, BU-TIV, peri-urban; LLVIP YOLOv8-Nano), MOTChallenge (COCO YOLOv8-Nano, person class) and
Cityscapes -> Foggy Cityscapes (YOLOv8-Nano trained on clear Cityscapes). Per item (recording, video or sequence) and seed
s in 0, 1, 2, the labelled frames are the first of the guard's draws of ten (b18_rcguard.py: draws(sid, s, 10, "random",
nv)[0]; Cityscapes: the first of the 50 draws of default_rng([16, s]) from its 100 guard frames), so the guard of
b18_rcguard.json is compared on the same frames. Methods (recipes of b19 and b21):
  ft   the source detector fine-tuned on the ten frames (100 epochs, batch 8, default augmentation, final epoch)
  ftp  the same on ten labelled frames drawn at random from the pool window (default_rng([22, sid, s]); for the 23
       recordings the frames of b21, default_rng([21, sid, s])); not for Cityscapes, which has no temporal order
  st   the ft model labels the pool by sliced inference (the setting's own teacher: tiles of half the input size,
       overlap 0.2, full frame, NMS 0.5, conf 0.001), pseudo-labels at tau = 0.55; a student initialised from ft
       trains on the pseudo-labelled pool plus the ten frames repeated ten times (50 epochs, batch 16, Cityscapes batch
       8, final epoch)
Input size: 640 px; Cityscapes 1280 px (its source and students). If the ten frames show no person, every method keeps
the source detector, as the guard does. Test AP50 with the matcher of b9_policy.py; the source detector is re-predicted once per
item and checked against the cached baseline.
Usage: b22_fewlabel_all.py prep | run <max_parallel> | job <kind> <name> | eval. Writes results/b22_fewlabel_all.json."""
import os, sys, glob, json, pickle, time, subprocess
import numpy as np
from PIL import Image
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, draws, L
from selection_study_helpers import load_gt

def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
PY = "/opt/conda/bin/python"; REP = 10; TAU = 0.55
D = f"{J}/data/b22"; RUNS = f"{J}/runs_b22"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"
CS = f"{J}/data/cityscapes"
SRCW = {"v8s": f"{B}/runs/CR_Base_v8s/weights/best.pt", "v8m": f"{J}/runs/J_Base_v8m/weights/best.pt", "coco": COCO_N,
        "ext": BASELINE, "mot": COCO_N, "cs": f"{J}/runs_cs/source/weights/last.pt"}
CLS = {"coco": [0], "mot": [0]}                     # COCO models: person class only; fine-tuned models have one class
NEED = {"v8s": 3.5, "v8m": 6, "cs": 6}              # GB of GPU memory a training run may take (default 2.5; st +2)

def lab(p): return p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
def link(src, dst):
    if not os.path.lexists(dst): os.symlink(os.path.realpath(src), dst)
def npeople(paths): return sum(sum(1 for l in open(lab(p)) if len(l.split()) == 5) for p in paths if os.path.exists(lab(p)))
def imgs(d): return sorted(glob.glob(f"{d}/*.jpg") + glob.glob(f"{d}/*.png"))

def items():
    """(group, item id, source key, val frames, pool image dir, labelled pool frames, test frames, input size)"""
    out = []
    for src in ("v8s", "v8m", "coco"):
        for sid, *_ in scenarios():
            pdir = sdir(sid, "pool_lab") if os.path.isdir(sdir(sid, "pool_lab")) else sdir(sid, "pool")
            out.append((src, sid, src, imgs(f"{sdir(sid, 'val')}/images"), f"{sdir(sid, 'pool')}/images",
                        [p for p in imgs(f"{pdir}/images") if os.path.exists(lab(p))], imgs(f"{sdir(sid, 'test')}/images"), 640))
    man = json.load(open(f"{J}/data/ext/manifest.json"))
    for k in sorted(man, key=int):
        d = f"{J}/data/ext/{man[k]['dataset']}/s{k}"
        out.append(("ext", int(k), "ext", imgs(f"{d}/val/images"), f"{d}/pool/images",
                    [p for p in imgs(f"{d}/pool_lab/images") if os.path.exists(lab(p))], imgs(f"{d}/test/images"), 640))
    for d in sorted(glob.glob(f"{J}/data/mot/s*")):
        if not os.path.isdir(d): continue
        sid = int(os.path.basename(d)[1:])
        out.append(("mot", sid, "mot", imgs(f"{d}/val/images"), f"{d}/pool/images",
                    [p for p in imgs(f"{d}/pool_lab/images") if os.path.exists(lab(p))], imgs(f"{d}/test/images"), 640))
    out.append(("cs", 0, "cs", imgs(f"{CS}/guard/images"), f"{CS}/pool/images", None, imgs(f"{CS}/test/images"), 1280))
    return out

def name(g, sid, s): return f"{g}_{sid}_s{s}"

def prep():
    os.makedirs(D, exist_ok=True); man = {}
    for g, sid, src, val, pool, plab, test, sz in items():
        nv = len(val)
        for s in (0, 1, 2):
            if g == "cs": idx = np.random.default_rng([16, s]).choice(nv, 10, replace=False)
            else: idx = draws(sid, s, 10, "random", nv)[0]
            sel = [val[int(i)] for i in idx]; n = name(g, sid, s); d = f"{D}/{n}"
            m = {"group": g, "sid": sid, "seed": s, "src": src, "imgsz": sz, "idx": [int(i) for i in idx], "people": npeople(sel),
                 "pool": pool, "n_pool": len(imgs(pool))}
            for sub in ("ft", "st"):
                os.makedirs(f"{d}/{sub}/images", exist_ok=True); os.makedirs(f"{d}/{sub}/labels", exist_ok=True)
            ext_ = lambda p: os.path.splitext(p)[1]
            for j, p in enumerate(sel):
                link(p, f"{d}/ft/images/lab{j:02d}{ext_(p)}"); link(lab(p), f"{d}/ft/labels/lab{j:02d}.txt")
                for r in range(REP): link(p, f"{d}/st/images/lab{j:02d}_{r}{ext_(p)}"); link(lab(p), f"{d}/st/labels/lab{j:02d}_{r}.txt")
            for sub in ("ft", "st"): open(f"{d}/{sub}.yaml", "w").write(f"path: {d}/{sub}\ntrain: images\nval: images\nnames:\n  0: person\n")
            if plab:
                rng = np.random.default_rng([21 if g in ("v8s", "v8m", "coco") else 22, sid, s])
                pick = [plab[i] for i in sorted(rng.choice(len(plab), min(10, len(plab)), replace=False))]
                os.makedirs(f"{d}/ftp/images", exist_ok=True); os.makedirs(f"{d}/ftp/labels", exist_ok=True)
                for j, p in enumerate(pick): link(p, f"{d}/ftp/images/lab{j:02d}{ext_(p)}"); link(lab(p), f"{d}/ftp/labels/lab{j:02d}.txt")
                open(f"{d}/ftp.yaml", "w").write(f"path: {d}/ftp\ntrain: images\nval: images\nnames:\n  0: person\n")
                m["ftp_frames"] = [os.path.basename(p) for p in pick]; m["ftp_people"] = npeople(pick)
            man[n] = m
        print("prep", g, sid, [man[name(g, sid, s)]["people"] for s in (0, 1, 2)], flush=True)
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B22_PREP_DONE", len(man), flush=True)

def sahi(weights, img_dir, sz):
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    dm = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=weights, confidence_threshold=0.001, device="cuda:0", image_size=sz)
    rec = []
    for p in imgs(img_dir):
        r = get_sliced_prediction(p, dm, slice_height=sz // 2, slice_width=sz // 2, overlap_height_ratio=0.2, overlap_width_ratio=0.2,
                                  postprocess_type="NMS", postprocess_match_metric="IOU", postprocess_match_threshold=0.5, verbose=0)
        ob = r.object_prediction_list
        rec.append({"im": os.path.basename(p), "det": np.array([[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy] for o in ob]).reshape(-1, 4),
                    "conf": np.array([o.score.value for o in ob])})
    return rec

def job(kind, n):
    """One training run in its own process; st first labels the pool with the fine-tuned detector."""
    from ultralytics import YOLO
    m = json.load(open(MAN))[n]; s, sz = m["seed"], m["imgsz"]; d = f"{D}/{n}"; bs = 8 if (kind != "st" or m["group"] == "cs") else 16
    cache = False if m["group"] == "cs" else "ram"
    if kind in ("ft", "ftp"): init, ep = SRCW[m["src"]], 100
    else:
        init, ep = f"{RUNS}/ft_{n}/weights/last.pt", 50
        rec = sahi(init, m["pool"], sz); nb = 0
        for r in rec:
            src = f"{m['pool']}/{r['im']}"; link(src, f"{d}/st/images/{r['im']}")
            W, H = map(float, Image.open(src).size); B_ = r["det"][r["conf"] >= TAU]; nb += len(B_)
            open(f"{d}/st/labels/{os.path.splitext(r['im'])[0]}.txt", "w").write("".join(
                f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}\n" for b in B_))
        json.dump({"boxes_per_frame": nb / max(len(rec), 1), "pool": len(rec)}, open(f"{d}/st_teacher.json", "w"))
    YOLO(init).train(data=f"{d}/{kind}.yaml", epochs=ep, imgsz=sz, batch=bs, workers=2 if kind != "st" else 4, cache=cache, device="cuda:0",
                     project=RUNS, name=f"{kind}_{n}", exist_ok=True, seed=s, plots=False, val=False)
    open(f"{RUNS}/{kind}_{n}/DONE", "w").write("ok")

def run(npar):
    """Launch every pending run, ft first, then ftp, then st (which needs its ft run). Runs start through gpu_gate: only
    when the GPU has the memory a run may need plus a margin, so that other users' jobs keep theirs; a run that fails
    (for example out of memory) is retried up to twice. The manifest is re-read when the queue is empty, so items added
    by a later prep are picked up."""
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True); running = []; tries = {}
    order = {"v8s": 1, "coco": 0, "ext": 2, "mot": 3, "v8m": 4, "cs": 5}
    def queue():
        man = json.load(open(MAN)); key_ = lambda kv: order[kv[1]["group"]]
        jobs = [("ft", n) for n, m in sorted(man.items(), key=key_) if m["people"] > 0]
        jobs += [("ftp", n) for n, m in sorted(man.items(), key=key_) if m.get("ftp_people", 0) > 0]
        jobs += [("st", n) for n, m in sorted(man.items(), key=key_) if m["people"] > 0]
        return man, jobs, [j for j in jobs if not os.path.exists(f"{RUNS}/{j[0]}_{j[1]}/DONE") and tries.get(j, 0) < 3]
    man, jobs, pending = queue()
    print(time.strftime("%H:%M:%S"), "pending", len(pending), "of", len(jobs), flush=True)
    while True:
        running = [r for r in running if r[0].poll() is None]
        if not pending and not running:
            man, jobs, pending = queue()
            if not pending: break
        for i, (kind, n) in enumerate(pending):
            if len(running) >= npar: break
            if kind == "st" and not os.path.exists(f"{RUNS}/ft_{n}/DONE"): continue
            if any(r[1] == (kind, n) for r in running): continue
            need = NEED.get(man[n]["group"], 2.5) + (2 if kind == "st" else 0)
            p = gpu_gate.try_launch([PY, os.path.abspath(__file__), "job", kind, n], f"{LOGS}/b22_{kind}_{n}.log", need)
            if p is None: continue                                  # too large for the free memory now: try a smaller run
            running.append((p, (kind, n))); pending.pop(i); tries[(kind, n)] = tries.get((kind, n), 0) + 1
            print(time.strftime("%H:%M:%S"), "launched", kind, n, "free GB now", round(gpu_gate.free_gb(), 1), flush=True)
            break
        time.sleep(20)
        for p, (kind, n) in list(running):
            if p.poll() is not None and not os.path.exists(f"{RUNS}/{kind}_{n}/DONE"):
                print(time.strftime("%H:%M:%S"), "FAILED", kind, n, "rc", p.returncode, "try", tries[(kind, n)], flush=True)
                if tries[(kind, n)] < 3: pending.append((kind, n))
    for p, _ in running: p.wait()
    print("B22_RUN_DONE", flush=True)

def predict(model, paths, sz, cls=None):
    out = []
    for i in range(0, len(paths), 16):
        arr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1] for p in paths[i:i + 16]]
        for r in model.predict(arr, imgsz=sz, conf=0.001, iou=0.5, max_det=300, verbose=False, device="cuda:0", classes=cls):
            out.append((r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)))
    return out

def evaluate():
    from ultralytics import YOLO
    man = json.load(open(MAN)); RC = json.load(open(f"{J}/results/b18_rcguard.json")); out_f = f"{J}/results/b22_fewlabel_all.json"
    out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    for g, sid, src, val, pool, plab, test, sz in items():
        key = f"{g}/{sid}"; gt = L(f"{J}/cache/b9/gt_{tag(sid)}_test.pkl") if g in ("v8s", "v8m", "coco") else load_gt(test); nt = len(gt)
        if g in ("v8s", "v8m", "coco"): bt = L(f"{J}/cache/b12/{g}_base_{tag(sid)}.pkl")["test"]; rc = RC["b12"].get(f"{g}/{tag(sid)}")
        elif g == "ext": bt = L(f"{J}/cache/ext/base_s{sid}.pkl")["test"]; rc = RC["ext"].get(str(sid))
        elif g == "mot": bt = L(f"{J}/cache/mot/base_s{sid}.pkl")["test"]; rc = RC["mot"].get(str(sid))
        else: bt = L(f"{J}/cache/cityscapes/base.pkl")["test"]; rc = RC["cityscapes"]
        base = ap_idx(*fmatch(gt, bt), np.arange(nt))
        R = out.get(key, {"group": g, "sid": sid, "base": base, "seeds": [{} for _ in range(3)]})
        if "base_check" not in R:
            R["base_check"] = ap_idx(*fmatch(gt, predict(YOLO(SRCW[src]), test, sz, CLS.get(g))), np.arange(nt))
        for s in (0, 1, 2):
            n = name(g, sid, s); m = man[n]; o = R["seeds"][s]; o["people"] = m["people"]; o["ftp_people"] = m.get("ftp_people")
            if rc and len(rc["seeds"]) == 3:
                o["guard"] = rc["seeds"][s]["M_n10"][0]["guard"][0]; o["rc"] = rc["seeds"][s]["M_n10"][0]["paired0.1"][0]
            for kind in ("ft", "ftp", "st"):
                if o.get(kind) is not None: continue
                people = m["people"] if kind != "ftp" else m.get("ftp_people")
                if people is None: continue                                   # no ftp (Cityscapes)
                if people == 0 or (kind == "st" and m["people"] == 0): o[kind] = base; continue
                run_ = f"{RUNS}/{kind}_{n}"
                if not os.path.exists(f"{run_}/DONE"): continue
                o[kind] = ap_idx(*fmatch(gt, predict(YOLO(f"{run_}/weights/last.pt"), test, sz)), np.arange(nt))
                if kind == "st" and os.path.exists(f"{D}/{n}/st_teacher.json"): o["st_teacher"] = json.load(open(f"{D}/{n}/st_teacher.json"))
        out[key] = R
        print("eval", key, round(base, 1), round(R["base_check"], 1), [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items() if k in ("ft", "ftp", "st", "guard")} for x in R["seeds"]], flush=True)
        json.dump(out, open(out_f + ".tmp", "w"), indent=1, default=float); os.replace(out_f + ".tmp", out_f)
    print("B22_EVAL_DONE", flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif step == "job": job(sys.argv[2], sys.argv[3])
    elif step == "eval": evaluate()
