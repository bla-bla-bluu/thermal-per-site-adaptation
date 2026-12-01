"""Fine-tuning on ten labelled frames across sessions: the b19 'ft' model of one session of a place (theta0 fine-tuned
on ten labelled validation frames of that session) is tested on the test window of the other session of the same
place (s03/s20 field track, s10/s11 pond and scrub, s18/s19 village rooftops; the sessions differ in day and
conditions). Compared with theta0 and with the other session's own 'ft' models (results/b19_fewshot.json).
Usage: b21_cross.py; writes results/b21_cross.json."""
import os, sys, glob, json
import numpy as np
from PIL import Image
os.environ.setdefault("JDOMAIN", "all")
from jcommon import *
from b9_policy import fmatch, ap_idx, L
from ultralytics import YOLO
from selection_study_helpers import predict
PAIRS = (("s03", "s20"), ("s20", "s03"), ("s10", "s11"), ("s11", "s10"), ("s18", "s19"), ("s19", "s18"))
F = json.load(open(f"{J}/results/b19_fewshot.json")); out = {}
for a, b in PAIRS:
    sid_b = int(b[1:]); gt = L(f"{J}/cache/b9/gt_{b}_test.pkl"); nt = len(gt)
    ps = sorted(glob.glob(f"{sdir(sid_b, 'test')}/images/*.jpg")); arr = [np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1] for p in ps]
    assert len(arr) == nt
    v = [ap_idx(*fmatch(gt, predict(YOLO(f"{J}/runs_fewshot/ft_{a}_s{s}/weights/last.pt"), arr)), np.arange(nt)) for s in (0, 1, 2)]
    out[f"{a}->{b}"] = {"cross_ft": v, "base_b": F[b]["base"], "own_ft_b": [x["ft"] for x in F[b]["seeds"]]}
    print(a, "->", b, "cross", round(float(np.mean(v)), 1), "theta0", round(F[b]["base"], 1), "own ft", round(float(np.mean(out[f"{a}->{b}"]["own_ft_b"])), 1), flush=True)
json.dump(out, open(f"{J}/results/b21_cross.json", "w"), indent=1, default=float)
print("B21_CROSS_DONE", flush=True)
