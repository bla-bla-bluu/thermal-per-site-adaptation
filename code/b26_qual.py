"""Detections for the qualitative figures, by fixed rules (no hand picking). Each panel: one test frame, its ground truth
and the boxes of one detector at confidence >= 0.5, with true positives (IoU >= 0.5, greedy by score) marked.
  main     rows: the two recordings with the largest gain and the two with the largest loss of self-training (final epoch,
           23 recordings), and s11 and s19, where the teacher finds almost nobody; frame: the test frame with the most
           people (ties: the earliest); detectors: theta0, self-training final epoch (seed 0), fine-tuned (seed 0)
  fail     (a, b) self-training on the two harmed recordings with the most false positives, frame with the most false
           positives; (c) s03, frame with the most people missed by self-training; (d, e) the moving MOTChallenge sequence
           where fine-tuning (seed 0) loses most against its source, the frame where fine-tuning adds the most errors
           (false positives plus missed people); (f, g) the fine-tuning runs on s16 with the highest and lowest test AP50
           over seeds and draws, the frame where the lowest adds the most errors
Writes results/qual/panels.json and copies the frames to results/qual/. Usage: b26_qual.py"""
import os, sys, glob, json, shutil, pickle
import numpy as np
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
import b22_fewlabel_all as B22
from selection_study_helpers import load_gt
from ultralytics import YOLO
OUT = f"{J}/results/qual"; os.makedirs(OUT, exist_ok=True); CONF = 0.5
FS = json.load(open(f"{J}/results/b19_fewshot.json"))
tag = B22.tag

def match(g, b, c):
    """greedy matching at IoU 0.5 of the boxes b (scores c, >= CONF) to ground truth g: (tp flags, matched gt flags)"""
    k = c >= CONF; b, c = b[k], c[k]; o = np.argsort(-c); b, c = b[o], c[o]; used = np.zeros(len(g), bool); tp = np.zeros(len(b), bool)
    for i, bb in enumerate(b):
        if len(g) == 0: break
        x1 = np.maximum(g[:, 0], bb[0]); y1 = np.maximum(g[:, 1], bb[1]); x2 = np.minimum(g[:, 2], bb[2]); y2 = np.minimum(g[:, 3], bb[3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = inter / ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter)
        iou[used] = -1; j = int(np.argmax(iou))
        if iou[j] >= 0.5: used[j] = True; tp[i] = True
    return b, c, tp, used

def preds_rec(sid, kind, seed=0, weights=None):
    """test-frame predictions of a recording of the 23: theta0 and the final student from the caches, others by inference"""
    t = tag(sid)
    if kind == "base": return L(f"{J}/cache/b6/baseline_{t}.pkl")["test"]
    if kind == "st":
        c = L(f"{J}/cache/b9/STm_{t}_seed{seed}.pkl")["test"]; return c[max(c)]
    ps = sorted(glob.glob(f"{sdir(sid, 'test')}/images/*.jpg")); return B22.predict(YOLO(weights), ps, 640)

def panel(img, g, p, label, ap, name):
    b, c, tp, used = match(g, *p); dst = f"{OUT}/{name}_{os.path.basename(img)}"
    shutil.copy(os.path.realpath(img), dst)
    return {"img": os.path.basename(dst), "gt": g.tolist(), "box": b.tolist(), "conf": c.tolist(), "tp": tp.tolist(), "found": used.tolist(),
            "label": label, "ap": ap, "tp_n": int(tp.sum()), "fp_n": int((~tp).sum()), "miss_n": int((~used).sum())}

def rec_data(sid):
    t = tag(sid); gt = L(f"{J}/cache/b9/gt_{t}_test.pkl"); ps = sorted(glob.glob(f"{sdir(sid, 'test')}/images/*.jpg")); assert len(ps) == len(gt)
    return t, gt, ps

out = {"main": [], "fail": []}
# main figure rows
SIDS = [s for s, *_ in scenarios()]; T = {s: tag(s) for s in SIDS}
gain = {}
for s in SIDS:
    t, gt, ps = rec_data(s); nt = len(gt)
    b = ap_idx(*fmatch(gt, preds_rec(s, "base")), np.arange(nt)); f = np.mean([ap_idx(*fmatch(gt, preds_rec(s, "st", q)), np.arange(nt)) for q in (0, 1, 2)])
    gain[s] = (f - b, b)
order = sorted(gain, key=lambda s: gain[s][0])
rows = order[::-1][:2] + order[:2] + [s for s in SIDS if tag(s) in ("s11", "s19")]
print("main rows", [tag(s) for s in rows], flush=True)
for s in rows:
    t, gt, ps = rec_data(s); nt = len(gt); i = int(np.argmax([len(x) for x in gt]))
    row = {"rec": t, "frame": os.path.basename(ps[i]), "panels": []}
    for kind, lab, w in (("base", "Urban detector", None), ("st", "Self-training", None), ("ft", "Fine-tuned on ten frames", f"{J}/runs_fewshot/ft_{t}_s0/weights/last.pt")):
        P = preds_rec(s, kind, 0, w); ap = ap_idx(*fmatch(gt, P), np.arange(nt))
        row["panels"].append(panel(ps[i], gt[i], P[i], lab, ap, t))
    out["main"].append(row); print(t, [round(p["ap"], 1) for p in row["panels"]], flush=True)

# failure figure
harmed = [s for s in SIDS if gain[s][0] < -2]
fpcount = {}
for s in harmed:
    t, gt, ps = rec_data(s); P = preds_rec(s, "st", 0)
    fpcount[s] = [int((~match(g, *p)[2]).sum()) for g, p in zip(gt, P)]
for s in sorted(harmed, key=lambda s: -sum(fpcount[s]))[:2]:
    t, gt, ps = rec_data(s); P = preds_rec(s, "st", 0); i = int(np.argmax(fpcount[s]))
    out["fail"].append({"kind": "st_fp", "rec": t, **panel(ps[i], gt[i], P[i], "Self-training: false positives on warm clutter", ap_idx(*fmatch(gt, P), np.arange(len(gt))), t)})
s = next(s for s in SIDS if tag(s) == "s03"); t, gt, ps = rec_data(s); P = preds_rec(s, "st", 0)
miss = [int((~match(g, *p)[3]).sum()) for g, p in zip(gt, P)]; i = int(np.argmax(miss))
out["fail"].append({"kind": "st_miss", "rec": t, **panel(ps[i], gt[i], P[i], "Self-training: missed people", ap_idx(*fmatch(gt, P), np.arange(len(gt))), t)})
# moving MOTChallenge camera where fine-tuning loses most
mm = json.load(open(f"{J}/data/mot/manifest.json")); best = None
for k, v in mm.items():
    if v["mount"] != "moving": continue
    ps = sorted(glob.glob(f"{J}/data/mot/s{k}/test/images/*.jpg")); gt = load_gt(ps); nt = len(gt)
    w = f"{J}/runs_b25/ft_mot_{k}_s0/weights/last.pt"
    if not os.path.exists(w): w = f"{J}/runs_b22/ft_mot_{k}_s0/weights/last.pt"
    P0 = B22.predict(YOLO(COCO_N), ps, 640, [0]); P1 = B22.predict(YOLO(w), ps, 640)
    a0, a1 = ap_idx(*fmatch(gt, P0), np.arange(nt)), ap_idx(*fmatch(gt, P1), np.arange(nt))
    if best is None or a1 - a0 < best[0]: best = (a1 - a0, k, ps, gt, P0, P1, a0, a1, v["video"])
_, k, ps, gt, P0, P1, a0, a1, vid = best
err = lambda g, p: (lambda m: int((~m[2]).sum()) + int((~m[3]).sum()))(match(g, *p))
i = int(np.argmax([err(g, p1) - err(g, p0) for g, p0, p1 in zip(gt, P0, P1)]))     # the frame where fine-tuning adds the most errors
out["fail"].append({"kind": "mot_src", "rec": vid, **panel(ps[i], gt[i], P0[i], "Moving camera: source detector", a0, vid)})
out["fail"].append({"kind": "mot_ft", "rec": vid, **panel(ps[i], gt[i], P1[i], "Moving camera: fine-tuned", a1, vid)})
# s16: the fine-tuning run with the lowest test AP50
s = next(s for s in SIDS if tag(s) == "s16"); t, gt, ps = rec_data(s); nt = len(gt)
B24 = json.load(open(f"{J}/results/b24_fewlabel_checks.json"))
cand = [(FS[t]["seeds"][q]["ft"], f"{J}/runs_fewshot/ft_{t}_s{q}/weights/last.pt") for q in (0, 1, 2)]
cand += [(v["ap"], f"{J}/runs_b24/{n}/weights/last.pt") for n, v in B24.items() if n.startswith("dr") and v["sid"] == s and os.path.exists(f"{J}/runs_b24/{n}/weights/last.pt")]
lo, hi = min(cand), max(cand); PH = B22.predict(YOLO(hi[1]), ps, 640); PL = B22.predict(YOLO(lo[1]), ps, 640)
i = int(np.argmax([err(g, pl) - err(g, ph) for g, ph, pl in zip(gt, PH, PL)]))  # the frame where the worst set adds the most errors
for (ap, w), P, lab in ((hi, PH, "Fine-tuned, best set of ten frames"), (lo, PL, "Fine-tuned, worst set of ten frames")):
    out["fail"].append({"kind": "ft_draw", "rec": t, **panel(ps[i], gt[i], P[i], lab, ap, t)})
json.dump(out, open(f"{OUT}/panels.json", "w"), indent=1)
print("B26_DONE", [(p["kind"], p["rec"], round(p["ap"], 1), p["tp_n"], p["fp_n"], p["miss_n"]) for p in out["fail"]], flush=True)
