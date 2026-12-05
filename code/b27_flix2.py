"""Development of FLIX on the gap window, never on the test window. For every recording, video or sequence and seed of
b25_flix.py, with the fold models and the final fine-tuned model already trained:
  dev   on the labelled frames V: per-frame matches of (1 - lam) theta0 + lam theta_ft^(k) on fold k, for lam in LAMS
        (pooled over the folds they give the cross-fitted score S(lam) of FLIX); on the gap window (labelled frames only):
        AP50 of (1 - lam) theta0 + lam theta for theta = theta_ft (FLIX) and theta = the uniform soup of theta_ft and the
        two fold models, for lam in LAMS
  test  test AP50 of one deployed model per item and seed, given by a selection rule fixed on the gap window
        (results/b27_rule.json: variant and lam per item and seed)
The gap window lies between the pool and the validation window and is used by no method, so selection rules for FLIX
can be compared on it and the test window is scored once. Usage: b27_flix2.py dev <worker> <n_workers> | merge |
test <worker> <n_workers> | merge_test; writes results/b27_dev.json and results/b27_test.json."""
import os, sys, glob, json, pickle
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
import b22_fewlabel_all as B22
import b24_fewlabel_checks as B24
import b25_flix as B25
from selection_study_helpers import load_gt

LAMS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0)
C = f"{J}/cache/b27"; os.makedirs(C, exist_ok=True)
import torch; torch.set_num_threads(4)
from PIL import Image
_S0 = {}

def load_arr(paths): return [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1] for p in paths]

def pred(model, arr, sz, cls=None):
    """predictions on preloaded frames (as b22_fewlabel_all.predict)"""
    out = []
    for i in range(0, len(arr), 16):
        for r in model.predict(arr[i:i + 16], imgsz=sz, conf=0.001, iou=0.5, max_det=300, verbose=False, device="cuda:0", classes=cls):
            out.append((r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy().reshape(-1)))
    return out

def gap_paths(g, sid):
    if g in ("nano", "v8s", "v8m", "coco"): d = f"{sdir(sid, 'gap')}/images"
    elif g == "ext":
        m = json.load(open(f"{J}/data/ext/manifest.json"))[str(sid)]; d = f"{J}/data/ext/{m['dataset']}/s{sid}/gap/images"
    elif g == "mot": d = f"{J}/data/mot/s{sid}/gap/images"
    else: return []
    return [p for p in B22.imgs(d) if os.path.exists(B22.lab(p))]

def soup(paths):
    """uniform average of the weights of several fine-tuned models of one source"""
    from ultralytics import YOLO
    y = YOLO(paths[0]); sds = [YOLO(p).model.state_dict() for p in paths]
    y.model.load_state_dict({k: (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
                             for k, v in sds[0].items()})
    return y

def interp_model(p0, m1, lam):
    """(1 - lam) p0 + lam m1, with m1 a loaded model"""
    from ultralytics import YOLO
    import copy
    y = copy.deepcopy(m1)
    if lam == 1.0: return y
    if p0 not in _S0: _S0[p0] = YOLO(p0).model.state_dict()
    s0 = _S0[p0]; s1 = m1.model.state_dict()
    y.model.load_state_dict({k: ((1 - lam) * s0[k].float() + lam * v.float()).to(v.dtype) if v.is_floating_point() else v for k, v in s1.items()})
    return y

def dev(worker, nw):
    from ultralytics import YOLO
    man = json.load(open(B25.MAN))
    for i, (g, sid, s, V, people, sz, test) in enumerate(B25.items24()):
        if i % nw != worker or people == 0: continue
        k_ = B25.item_key(g, sid, s); out = f"{C}/dev_{k_}.pkl"
        if os.path.exists(out): continue
        src0, srcI = B24.SRCW[g], B25.src_interp(g); cls0 = B22.CLS.get(g)
        o = {"g": g, "sid": sid, "seed": s, "nV": len(V)}
        # cross-fitted matches on V
        gV = load_gt(V); AV = load_arr(V); p0V = pred(YOLO(src0), AV, sz, cls0); fd = B25.folds(sid, s, len(V)); o["folds"] = fd
        PV = {lam: [None] * len(V) for lam in LAMS}; fmods = {}
        for k, f in enumerate(fd):
            n = f"cf{k}_{k_}"
            if n in man: fmods[k] = YOLO(f"{B25.RUNS}/{n}/weights/last.pt")
            sub = [AV[j] for j in f]
            for lam in LAMS:
                pr = [p0V[j] for j in f] if (lam == 0.0 or k not in fmods) else pred(interp_model(srcI, fmods[k], lam), sub, sz)
                for j, x in zip(f, pr): PV[lam][j] = x
        o["V"] = {lam: fmatch(gV, PV[lam]) for lam in LAMS}
        # gap window
        G = gap_paths(g, sid); o["nG"] = len(G)
        if G:
            gG = load_gt(G); allg = np.arange(len(G)); AG = load_arr(G)
            o["gap_base"] = ap_idx(*fmatch(gG, pred(YOLO(src0), AG, sz, cls0)), allg)
            ft = YOLO(B25.ft_final(g, sid, s))
            parts = [B25.ft_final(g, sid, s)] + [f"{B25.RUNS}/cf{k}_{k_}/weights/last.pt" for k in fmods]
            sp = soup(parts)
            o["gap"] = {}
            for name, m1 in (("ft", ft), ("soup", sp)):
                o["gap"][name] = {lam: (o["gap_base"] if lam == 0.0 else ap_idx(*fmatch(gG, pred(interp_model(srcI, m1, lam), AG, sz)), allg)) for lam in LAMS}
        pickle.dump(o, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
        print("dev", k_, len(V), o["nG"], round(o.get("gap_base", -1), 1), {l: round(v, 1) for l, v in o.get("gap", {}).get("ft", {}).items()} if o["nG"] else "", flush=True)
    print("B27_DEV_DONE", worker, flush=True)

def merge(prefix, outname):
    out = {}
    for f in sorted(glob.glob(f"{C}/{prefix}_*.pkl")):
        o = pickle.load(open(f, "rb")); k_ = os.path.basename(f)[len(prefix) + 1:-4]
        if "V" in o: o["V"] = {str(l): [[(c.tolist(), t.tolist()) for c, t in fm], ng.tolist()] for l, (fm, ng) in o["V"].items()}
        if "gap" in o: o["gap"] = {n: {str(l): v for l, v in d.items()} for n, d in o["gap"].items()}
        out[k_] = o
    json.dump(out, open(f"{J}/results/{outname}", "w"), default=float); print("merged", len(out), outname, flush=True)

def test(worker, nw):
    """test AP50 of the deployed model of the selection rule fixed on the gap window"""
    from ultralytics import YOLO
    rule = json.load(open(f"{J}/results/b27_rule.json")); man = json.load(open(B25.MAN))
    for i, (g, sid, s, V, people, sz, test_) in enumerate(B25.items24()):
        k_ = B25.item_key(g, sid, s)
        if i % nw != worker or people == 0 or k_ not in rule: continue
        out = f"{C}/test_{k_}.pkl"
        if os.path.exists(out): continue
        r = rule[k_]; srcI = B25.src_interp(g)
        gt = L(f"{J}/cache/b9/gt_{B22.tag(sid)}_test.pkl") if g in ("nano", "v8s", "v8m", "coco") else load_gt(test_); nt = len(gt)
        o = {}
        for name, (variant, lam) in r.items():
            if lam == 0.0: o[name] = None; continue          # the source detector: its test AP50 is in b25_flix.json
            if variant == "ft": m1 = YOLO(B25.ft_final(g, sid, s))
            else:
                parts = [B25.ft_final(g, sid, s)] + [f"{B25.RUNS}/cf{k}_{k_}/weights/last.pt" for k in range(B25.K) if f"cf{k}_{k_}" in man]
                m1 = soup(parts)
            o[name] = ap_idx(*fmatch(gt, B22.predict(interp_model(srcI, m1, lam), test_, sz)), np.arange(nt))
        pickle.dump(o, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out); print("test", k_, {n: (round(v, 1) if v is not None else None) for n, v in o.items()}, flush=True)
    print("B27_TEST_DONE", worker, flush=True)

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "dev": dev(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "merge": merge("dev", "b27_dev.json")
    elif step == "test": test(int(sys.argv[2]), int(sys.argv[3]))
    elif step == "merge_test": merge("test", "b27_test.json")
