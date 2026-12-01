"""Elapsed time between the labelled frames and the start of the test window, for the b19 'ft' frames (validation
window) and the b21 'ftp' frames (pool window). FLC-Rural: release frame index at 5 fps; forest: video frame index at the
video's frame rate (s106 joins two consecutive files of one view; their mean rate). Forest videos are read from
FOREST_VIDEOS. Run from JROOT. Usage: b21_gaps.py; writes results/b21_gaps.json."""
import os, glob, json, sys
sys.path.insert(0, "code"); os.environ["JDOMAIN"] = "all"
from jcommon import *
import cv2
def tag(sid): return f"s{sid:02d}" if sid < 100 else f"s{sid}"
FV = os.environ.get("FOREST_VIDEOS", "/path/to/forest_videos")
fman = json.load(open("data/forest/manifest.json")); FPS = {}
for k, v in fman.items():
    FPS[int(k)] = sum(cv2.VideoCapture(f"{FV}/{f}").get(cv2.CAP_PROP_FPS) for f in v["video"].split("+")) / len(v["video"].split("+"))   # s106: two consecutive files of view 4
idx = lambda p: int(os.path.basename(os.path.realpath(p)).split(".")[0])
man = json.load(open("data/b21/manifest.json")); out = {}
for k, v in man.items():
    sid = v["sid"]; fps = FPS[sid] if sid >= 100 else 5.0
    tt = sorted(idx(p) for p in glob.glob(f"{sdir(sid, 'test')}/images/*.jpg"))
    ft = [idx(p) for p in glob.glob(f"data/fewshot/{k}/ft/images/*.jpg")]; fp = [idx(p) for p in glob.glob(f"data/b21/{k}/ftp/images/*.jpg")]
    out[k] = {"sid": sid, "fps": fps, "test_start_s": tt[0] / fps, "test_len_s": (tt[-1] - tt[0]) / fps,
              "ft_gap_s": [(tt[0] - i) / fps for i in ft], "ftp_gap_s": [(tt[0] - i) / fps for i in fp]}
    if not all(g > 0 for g in out[k]["ft_gap_s"] + out[k]["ftp_gap_s"]): print("NONPOS", k, tt[:3], sorted(ft)[-3:], sorted(fp)[-3:])
json.dump(out, open("results/b21_gaps.json", "w"), indent=1)
import numpy as np
med = lambda key: np.median([np.mean(x[key]) for x in out.values()])
print("median over recording-seeds of the mean gap (s): ft", round(med("ft_gap_s"), 1), "ftp", round(med("ftp_gap_s"), 1), "test length", round(np.median([x["test_len_s"] for x in out.values()]), 1))
for k in sorted(out)[::3]: x = out[k]; print(k, round(np.mean(x["ft_gap_s"]), 1), round(np.mean(x["ftp_gap_s"]), 1), round(x["test_len_s"], 1))
