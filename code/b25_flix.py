"""Few-label fine-tuning with a cross-fitted interpolation check (FLIX). The ten labelled frames V are used both to adapt
the source detector theta0 and to decide how far to move from it, without further labels:
  1. theta_ft: theta0 fine-tuned on V (the recipe of b19/b22: 100 epochs, batch 8, final epoch)
  2. V is split into K = 2 folds (default_rng([31, sid, s])); theta_ft^(k) is theta0 fine-tuned on V without fold k
  3. for lam in LAMS, the weights (1 - lam) theta0 + lam theta_ft^(k) predict fold k; the cross-fitted score S(lam) is
     the AP50 of these predictions pooled over both folds (lam = 0: theta0 itself)
  4. lam* = argmax S (ties to the larger lam); FLIX deploys (1 - lam*) theta0 + lam* theta_ft
  5. FLIX-F additionally keeps theta0 unless the alpha-quantile (alpha = 0.1) of the gain of lam* over theta0 on 1000
     bootstrap resamples of the held-out frames is positive (resamples without a person skipped; fewer than 20: theta0)
Interpolation averages every floating-point weight and batch-normalisation statistic. For the COCO YOLOv8-Nano (settings
'coco' and 'mot'), theta0 is first reduced to its person class (PERSON) so that the fine-tuned and source weights share a
head; these settings also rerun fine-tuning, head-only fine-tuning, fine-tuning on pool frames and the fine-tuned teacher
from PERSON. The frames V are those of b22/b24 (the guard's first draw per seed). Runs start through gpu_gate.
Usage: b25_flix.py person | prep | run <max_parallel> | job <name> | eval; writes results/b25_flix.json."""
import os, sys, glob, json, time
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
import b22_fewlabel_all as B22
import b24_fewlabel_checks as B24
from selection_study_helpers import load_gt

D = f"{J}/data/b25"; RUNS = f"{J}/runs_b25"; MAN = f"{D}/manifest.json"; LOGS = f"{J}/logs"
PERSON = f"{J}/weights/coco_person_yolov8n.pt"
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0); K = 2; ALPHA = 0.1; NB = 1000; COCO = ("coco", "mot")

def item_key(g, sid, s): return f"{g}_{sid}_s{s}"
def src_interp(g): return PERSON if g in COCO else B24.SRCW[g]
def ft_final(g, sid, s):
    if g == "nano": return f"{J}/runs_fewshot/ft_{B22.tag(sid)}_s{s}/weights/last.pt"
    if g in COCO: return f"{RUNS}/ft_{item_key(g, sid, s)}/weights/last.pt"
    return f"{B22.RUNS}/ft_{item_key(g, sid, s)}/weights/last.pt"
def folds(sid, s, n):
    perm = np.random.default_rng([31, sid, s]).permutation(n)
    return [sorted(int(i) for i in perm[k::K]) for k in range(K)]

def person():
    """COCO YOLOv8-Nano reduced to its person class: the last convolution of each classification branch keeps channel 0."""
    import torch, torch.nn as nn
    from ultralytics import YOLO
    m = YOLO(COCO_N).model; d = m.model[-1]
    for seq in d.cv3:
        c = seq[-1]; n_ = nn.Conv2d(c.in_channels, 1, 1, bias=True)
        n_.weight.data = c.weight.data[:1].clone(); n_.bias.data = c.bias.data[:1].clone(); seq[-1] = n_
    d.nc = 1; d.no = 1 + d.reg_max * 4; m.nc = 1; m.names = {0: "person"}; m.yaml["nc"] = 1
    os.makedirs(os.path.dirname(PERSON), exist_ok=True); torch.save({"model": m, "train_args": {}, "epoch": -1}, PERSON)
    print("saved", PERSON, flush=True)

def items24():
    """(group, sid, seed, labelled frame paths, people, input size) of the b24 'hd' entries: the frames of b22 and b19"""
    man = json.load(open(B24.MAN)); vals = {(g, sid): (val, test, sz) for g, sid, src, val, pool, plab, test, sz in B24.items()}
    out = []
    for n, m in sorted(man.items()):
        if m["kind"] != "hd": continue
        val, test, sz = vals[(m["group"], m["sid"])]
        out.append((m["group"], m["sid"], m["seed"], [val[i] for i in m["idx"]], m["people"], sz, test))
    return out

def mkdir_frames(d, paths, rep=1):
    os.makedirs(f"{d}/images", exist_ok=True); os.makedirs(f"{d}/labels", exist_ok=True)
    for j, p in enumerate(paths):
        for r in range(rep):
            sfx = f"{j:02d}_{r}" if rep > 1 else f"{j:02d}"
            B22.link(p, f"{d}/images/lab{sfx}{os.path.splitext(p)[1]}"); B22.link(B22.lab(p), f"{d}/labels/lab{sfx}.txt")
    open(f"{d}.yaml", "w").write(f"path: {d}\ntrain: images\nval: images\nnames:\n  0: person\n")
    return f"{d}.yaml"

def prep():
    os.makedirs(D, exist_ok=True); man = {}; b22 = json.load(open(B22.MAN))
    for g, sid, s, V, people, sz, test in items24():
        k_ = item_key(g, sid, s); d = f"{D}/{k_}"; base = dict(g=g, sid=sid, seed=s, imgsz=sz, need=B22.NEED.get(g, 2.5))
        if people == 0: continue
        for k, f in enumerate(folds(sid, s, len(V))):
            tr = [p for i, p in enumerate(V) if i not in f]
            if B22.npeople(tr) == 0: continue
            man[f"cf{k}_{k_}"] = dict(base, kind="cf", init=src_interp(g), data=mkdir_frames(f"{d}/cf{k}", tr), epochs=100, batch=8)
        if g in COCO:
            man[f"ft_{k_}"] = dict(base, kind="ft", init=PERSON, data=mkdir_frames(f"{d}/ft", V), epochs=100, batch=8)
            man[f"hd_{k_}"] = dict(base, kind="hd", init=PERSON, data=f"{d}/ft.yaml", epochs=100, batch=8)
            if b22[k_].get("ftp_people", 0) > 0:
                man[f"ftp_{k_}"] = dict(base, kind="ftp", init=PERSON, data=f"{B22.D}/{k_}/ftp.yaml", epochs=100, batch=8)
            man[f"st_{k_}"] = dict(base, kind="st", init=f"{RUNS}/ft_{k_}/weights/last.pt", after=f"ft_{k_}", pool=b22[k_]["pool"],
                                   data=mkdir_frames(f"{d}/st", V, rep=10), epochs=50, batch=16, need=base["need"] + 2)
        print("prep", k_, flush=True)
    json.dump(man, open(MAN + ".tmp", "w"), indent=1); os.replace(MAN + ".tmp", MAN); print("B25_PREP_DONE", len(man), flush=True)

def job(n):
    from ultralytics import YOLO
    from PIL import Image
    m = json.load(open(MAN))[n]
    if m["kind"] == "st":
        d = m["data"][:-5]; nb = 0; rec = B22.sahi(m["init"], m["pool"], m["imgsz"])
        for r in rec:
            src = f"{m['pool']}/{r['im']}"; B22.link(src, f"{d}/images/{r['im']}")
            W, H = map(float, Image.open(src).size); B_ = r["det"][r["conf"] >= B22.TAU]; nb += len(B_)
            open(f"{d}/labels/{os.path.splitext(r['im'])[0]}.txt", "w").write("".join(
                f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}\n" for b in B_))
    kw = {"freeze": B24.FREEZE} if m["kind"] == "hd" else {}
    if m["g"] in COCO:                                   # keep the person head as loaded (a rebuilt nc=1 head is narrower)
        from ultralytics.models.yolo.detect import DetectionTrainer
        class KeepTrainer(DetectionTrainer):
            def get_model(self, cfg=None, weights=None, verbose=True): return weights
        kw["trainer"] = KeepTrainer
    YOLO(m["init"]).train(data=m["data"], epochs=m["epochs"], imgsz=m["imgsz"], batch=m["batch"], workers=2 if m["kind"] != "st" else 4,
                          cache=False if m["g"] == "cs" else "ram", device="cuda:0", project=RUNS, name=n, exist_ok=True,
                          seed=m["seed"], plots=False, val=False, **kw)
    open(f"{RUNS}/{n}/DONE", "w").write("ok")

def run(npar):
    import gpu_gate
    os.makedirs(RUNS, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    man = json.load(open(MAN)); order = {"ft": 0, "cf": 1, "hd": 2, "ftp": 3, "st": 4}
    done = lambda n: os.path.exists(f"{RUNS}/{n}/DONE")
    pend = sorted([n for n in man if not done(n)], key=lambda n: order[man[n]["kind"]]); running = []; tries = {}
    print(time.strftime("%H:%M:%S"), "pending", len(pend), flush=True)
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, n in enumerate(pend):
            if len(running) >= npar: break
            if man[n].get("after") and not done(man[n]["after"]): continue
            p = gpu_gate.try_launch([B22.PY, os.path.abspath(__file__), "job", n], f"{LOGS}/b25_{n}.log", man[n]["need"], settle=15)
            if p is None: continue
            running.append((p, n)); pend.pop(i); tries[n] = tries.get(n, 0) + 1
            print(time.strftime("%H:%M:%S"), "launched", n, flush=True); break
        time.sleep(5)
        for p, n in list(running):
            if p.poll() is not None and not done(n):
                print(time.strftime("%H:%M:%S"), "FAILED", n, p.returncode, flush=True); running.remove((p, n))
                if tries[n] < 3: pend.append(n)
    print("B25_RUN_DONE", flush=True)

def interp(p0, p1, lam):
    from ultralytics import YOLO
    y = YOLO(p1)
    if lam == 1.0: return y
    s1 = y.model.state_dict(); s0 = YOLO(p0).model.state_dict()
    assert s0.keys() == s1.keys() and all(s0[k].shape == v.shape for k, v in s1.items())
    y.model.load_state_dict({k: ((1 - lam) * s0[k].float() + lam * v.float()).to(v.dtype) if v.is_floating_point() else v for k, v in s1.items()})
    return y

def evaluate():
    from ultralytics import YOLO
    man = json.load(open(MAN)); b24 = json.load(open(f"{J}/results/b24_fewlabel_checks.json"))
    FS = json.load(open(f"{J}/results/b19_fewshot.json")); FA = json.load(open(f"{J}/results/b22_fewlabel_all.json"))
    out_f = f"{J}/results/b25_flix.json"; out = json.load(open(out_f)) if os.path.exists(out_f) else {}
    rng = np.random.default_rng(2031)
    for g, sid, s, V, people, sz, test in items24():
        k_ = item_key(g, sid, s)
        if k_ in out: continue
        h = b24[f"hd0_{g}_{sid}_s{s}"]; o = {"g": g, "sid": sid, "seed": s, "people": people, "base": h["base"], "guard": h.get("guard"), "hd": h["ap"]}
        if people == 0:
            o.update(flix=h["base"], flixf=h["base"], lam=0.0, lamf=0.0); out[k_] = o; continue
        fts = [n for n in (f"ft_{k_}", f"st_{k_}", f"hd_{k_}", f"ftp_{k_}", *[f"cf{k}_{k_}" for k in range(K)]) if n in man]
        if not all(os.path.exists(f"{RUNS}/{n}/DONE") for n in fts): continue
        # cross-fitted scores on the labelled frames
        gV = load_gt(V); src0 = B24.SRCW[g]; p0 = B22.predict(YOLO(src0), V, sz, B22.CLS.get(g)); fd = folds(sid, s, len(V))
        P = {lam: [None] * len(V) for lam in LAMS}
        for k, f in enumerate(fd):
            fm_ = f"{RUNS}/cf{k}_{k_}/weights/last.pt"; sub = [V[i] for i in f]
            for lam in LAMS:
                pr = [p0[i] for i in f] if (lam == 0.0 or f"cf{k}_{k_}" not in man) else B22.predict(interp(src_interp(g), fm_, lam), sub, sz)
                for i, x in zip(f, pr): P[lam][i] = x
        FM = {lam: fmatch(gV, P[lam]) for lam in LAMS}; allv = np.arange(len(V))
        S = {lam: ap_idx(*FM[lam], allv) for lam in LAMS}
        lam_ = max(LAMS, key=lambda l: (round(S[l], 6), l))
        ngt = FM[0.0][1]; gains = []
        for _ in range(NB):
            b = rng.integers(0, len(V), len(V))
            if ngt[b].sum() == 0: continue
            gains.append(ap_idx(FM[lam_][0], ngt, b) - ap_idx(FM[0.0][0], ngt, b))
        lamf = lam_ if (lam_ > 0 and len(gains) >= 20 and np.quantile(gains, ALPHA) > 0) else 0.0
        # test AP50 of every lam with the final fine-tuned detector
        gt = L(f"{J}/cache/b9/gt_{B22.tag(sid)}_test.pkl") if g in ("nano", "v8s", "v8m", "coco") else load_gt(test); nt = len(gt)
        ap = lambda y: ap_idx(*fmatch(gt, B22.predict(y, test, sz)), np.arange(nt))
        T = {0.0: h["base"]}
        if g == "nano": T[1.0] = FS[B22.tag(sid)]["seeds"][s]["ft"]
        elif g in COCO: T[1.0] = ap(YOLO(ft_final(g, sid, s)))
        else: T[1.0] = FA[f"{g}/{sid}"]["seeds"][s]["ft"]
        for lam in (0.25, 0.5, 0.75): T[lam] = ap(interp(src_interp(g), ft_final(g, sid, s), lam))
        o.update(S={str(l): v for l, v in S.items()}, test={str(l): v for l, v in T.items()}, lam=lam_, lamf=lamf, flix=T[lam_], flixf=T[lamf],
                 nboot=len(gains), folds=fd)
        if g in COCO:
            for kind in ("hd", "ftp", "st"):
                n = f"{kind}_{k_}"
                o[f"person_{kind}"] = ap(YOLO(f"{RUNS}/{n}/weights/last.pt")) if n in man else h["base"]
        out[k_] = o
        print("eval", k_, round(h["base"], 1), "S", {l: round(v, 1) for l, v in S.items()}, "lam", lam_, lamf,
              "test", {l: round(v, 1) for l, v in T.items()}, flush=True)
        json.dump(out, open(out_f + ".tmp", "w"), indent=1, default=float); os.replace(out_f + ".tmp", out_f)
    print("B25_EVAL_DONE", len(out), flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "person": person()
    elif step == "prep": prep()
    elif step == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif step == "job": job(sys.argv[2])
    elif step == "eval": evaluate()
