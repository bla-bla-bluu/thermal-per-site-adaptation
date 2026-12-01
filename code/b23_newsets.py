"""Three further fixed-camera thermal settings in the per-recording protocol, built into data/ext like
CAMEL and BIRDSAI (b10_ext_build.py) so that b10_ext_pipeline.py, b18_rcguard.py and b22_fewlabel_all.py treat them alike.
  periurban  daytime peri-urban LWIR recordings (one fixed camera, one afternoon, seven clips 1-3 and 5-8; 10 fps, every
             frame annotated; not public); every clip is a recording adapted and tested on its own, split in time, at
             5 fps (every second frame). Frames from PERIURBAN_FRAMES (<clip>_<frame>.png), YOLO labels from the
             folders listed in PERIURBAN_LABELS (separated by ':').
  osu        OSU Thermal Pedestrian Database (OTCBVS 01; Davis and Keck, WACV 2005): one rooftop camera, ten sequences
             recorded on eight days between 12 and 23 April 2004, 284 frames (360 x 240) with person boxes; one recording
             in temporal order (sequence, frame), every frame used (sparse, non-uniform sampling)
  butiv      BU-TIV (Wu et al., PBVS 2014): fixed FLIR SC8000 cameras with every person annotated: Marathon sequences 2-4
             (1024 x 512; class people only, other road users are background), Atrium (two views) and Lab (three views,
             512 x 512); 16-bit frames (nuc) rendered to 8 bits with a per-frame stretch between the 1st and 99th percentiles;
             every fifth frame, as for CAMEL
Split as in b10_ext_build.py: boundaries at the 50, 60 and 70% quantiles of the labelled frames' order; pool, gap, validation
and test windows. Manifest entries carry "site": recordings of one site (the clips, the views of one scene) form one
independent item in the statistics. Usage: b23_newsets.py build periurban|osu|butiv | pipeline <max_parallel>."""
import os, sys, glob, json, re, collections
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
J = os.environ.get("JROOT", "/path/to/work"); OUT = f"{J}/data/ext"; RAW = f"{J}/external"

def to_jpg(src, dst, stretch=False):
    if os.path.exists(dst): return
    os.makedirs(os.path.dirname(dst), exist_ok=True); im = Image.open(src)
    if stretch:
        a = np.asarray(im).astype(np.float64); lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8); im = Image.fromarray(a)
    im.convert("RGB").save(dst, quality=95)

def build(ds, vids, base_id, step):
    """vids: (name, {frame: image}, {frame: [[x1, y1, x2, y2], ...]}, labelled frames, site); step: keep every step-th frame"""
    man = {}
    for n, (v, ims, A, lab, site) in enumerate(vids):
        sid = base_id + n; lab = sorted(f for f in lab if f in ims)
        q = np.quantile(lab, [0.5, 0.6, 0.7]); b1, b2, b3 = q
        allf = sorted(f for f in ims if lab[0] <= f <= lab[-1])
        parts = {"pool": [f for f in allf if f < b1][::step], "gap": [f for f in allf if b1 <= f < b2][::step],
                 "val": [f for f in lab if b2 <= f < b3][::step], "test": [f for f in lab if f >= b3][::step]}
        labset = set(lab)
        for p, frames in parts.items():
            d = f"{OUT}/{ds}/s{sid}/{p}"; os.makedirs(f"{d}/images", exist_ok=True); os.makedirs(f"{d}/labels", exist_ok=True)
            for f in frames:
                if isinstance(ims[f], tuple): to_jpg(ims[f][0], ims[f][1], stretch=True); ims[f] = ims[f][1]
                src = ims[f]; dst = f"{d}/images/{f:06d}.jpg"
                if not os.path.islink(dst): os.symlink(src, dst)
                if f in labset:
                    W, H = Image.open(src).size
                    open(f"{d}/labels/{f:06d}.txt", "w").write("".join(
                        f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n" for x1, y1, x2, y2 in A.get(f, [])))
        f0 = next(f for f in parts["test"]); W, H = Image.open(ims[f0]).size
        man[str(sid)] = {"dataset": ds, "video": v, "mount": "fixed", "site": site, "size": [W, H], "step": step,
                         **{f"n_{p}": len(fr) for p, fr in parts.items()},
                         "test_people": int(sum(len(A.get(f, [])) for f in parts["test"])),
                         "median_box": [float(np.median([b[2] - b[0] for f in parts["test"] for b in A.get(f, [])] or [0])),
                                        float(np.median([b[3] - b[1] for f in parts["test"] for b in A.get(f, [])] or [0]))]}
        print(ds, sid, v, man[str(sid)], flush=True)
    return man

def periurban():
    """clips of the daytime set with their YOLO labels (every frame)"""
    labs = {}
    for d in os.environ.get("PERIURBAN_LABELS", "/path/to/labels").split(":"):
        for f in glob.glob(f"{d}/*.txt"): labs[os.path.basename(f)[:-4]] = f
    src = os.environ.get("PERIURBAN_FRAMES", "/path/to/periurban/lwir"); vids = []
    clips = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(f"{src}/*.png")})
    for c in clips:
        ims, A = {}, {}
        for p in sorted(glob.glob(f"{src}/{c}_*.png")):
            k = os.path.basename(p)[:-4]; f = int(k.split("_")[1])
            if k not in labs: continue
            dst = f"{RAW}/periurban/jpg/{k}.jpg"; to_jpg(p, dst); ims[f] = dst; W, H = Image.open(dst).size; A[f] = []
            for l in open(labs[k]):
                q = l.split()
                if len(q) == 5:
                    cx, cy, w, h = map(float, q[1:]); A[f].append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        fr = sorted(ims)[::2]                                       # 10 fps -> 5 fps
        vids.append((c, {f: ims[f] for f in fr}, A, set(fr), "periurban"))
    return vids

def osu():
    vids_ims, A, lab = {}, {}, set(); x = f"{RAW}/osu/x"; f = 0
    for s in sorted(glob.glob(f"{x}/000*")):
        lines = [l.strip() for l in open(f"{s}/groundTruth.txt", errors="ignore") if l.strip() and not l.startswith("%")]
        for l in lines[1:]:
            name = l.split()[0]; boxes = [list(map(float, b.split())) for b in re.findall(r"\(([^)]*)\)", l)]
            dst = f"{RAW}/osu/jpg/{os.path.basename(s)}_{name[:-4]}.jpg"; to_jpg(f"{s}/{name}", dst)
            vids_ims[f] = dst; A[f] = boxes; lab.add(f); f += 1
    return [("osu_rooftop", vids_ims, A, lab, "osu")]

NEWDS = ("periurban", "osu", "butiv"); PY = "/opt/conda/bin/python"

def gated(cmd, log, need, wait=True):
    import gpu_gate, time
    while True:
        p = gpu_gate.try_launch(cmd, log, need, priority=True)
        if p is not None or not wait: return p
        time.sleep(30)

def pipeline(npar):
    """The source-free pipeline of b10_ext_pipeline.py (teacher, pseudo-labels, students EXm, EXne and the supervised EXsup
    with seeds 0-2 and the same training command, per-epoch predictions, policy) for the new settings, every GPU step through
    gpu_gate. prep, epochs and policy run over all external videos; finished caches and runs are skipped, and the result
    files are rewritten with every video."""
    import time, subprocess, gpu_gate
    from jcommon import COCO_N
    gpu_gate.hold(True)                                     # the few-label runs of b22 wait while this pipeline runs
    man = json.load(open(f"{OUT}/manifest.json")); new = sorted(int(k) for k, v in man.items() if v["dataset"] in NEWDS)
    D = lambda sid: f"{OUT}/{man[str(sid)]['dataset']}/s{sid}"; RUNS = f"{J}/runs_ext"
    p = gated([PY, f"{HERE}/b10_ext_pipeline.py", "prep"], f"{J}/logs/b23_prep.log", 2.0); p.wait(); print(time.strftime("%H:%M:%S"), "prep rc", p.returncode, flush=True)
    jobs = [(f"{pre}_s{sid}_seed{k}", f"{D(sid)}_{var}.yaml", k, keep) for pre, var, keep in (("EXm", "t055", True), ("EXne", "t055ne", True), ("EXsup", "sup", False))
            for k in (0, 1, 2) for sid in new]
    running = []; tries = collections.Counter()
    pend = [j for j in jobs if not os.path.exists(f"{RUNS}/{j[0]}/DONE")]
    while pend or running:
        running = [r for r in running if r[0].poll() is None]
        for i, (name, data, seed, keep) in enumerate(pend):
            if len(running) >= npar: break
            sp = ", save_period=1" if keep else ""
            code = (f"from ultralytics import YOLO; YOLO('{COCO_N}').train(data='{data}', epochs=50, imgsz=640, batch=16, device='cuda:0', "
                    f"workers=4, cache='ram', project='{RUNS}', name='{name}', exist_ok=True, patience=50, seed={seed}, plots=False{sp}); "
                    f"open('{RUNS}/{name}/DONE','w').write('ok')")
            q = gated([PY, "-c", code], f"{J}/logs/train_{name}.log", 4.0, wait=False)
            if q is None: break
            running.append((q, name)); pend.pop(i); tries[name] += 1; print(time.strftime("%H:%M:%S"), "launched", name, flush=True); break
        time.sleep(20)
        for q, name in list(running):
            if q.poll() is not None and not os.path.exists(f"{RUNS}/{name}/DONE"):
                print(time.strftime("%H:%M:%S"), "FAILED", name, q.returncode, flush=True)
                if tries[name] < 3: pend.append(next(j for j in jobs if j[0] == name))
    print(time.strftime("%H:%M:%S"), "B23_TRAIN_DONE", flush=True)
    p = gated([PY, f"{HERE}/b10_ext_pipeline.py", "epochs", "b23"], f"{J}/logs/b23_epochs.log", 2.0); p.wait(); print("epochs rc", p.returncode, flush=True)
    p = gated([PY, f"{HERE}/b10_ext_pipeline.py", "policy"], f"{J}/logs/b23_policy.log", 2.0); p.wait(); print("policy rc", p.returncode, flush=True)
    gpu_gate.hold(False); print(time.strftime("%H:%M:%S"), "B23_PIPE_DONE", flush=True)

def butiv():
    """BU-TIV sequences with every person annotated; annotation frame n is image n, image n - 1, or (Atrium, Lab) the n-th
    image in sorted order"""
    import tarfile, xml.etree.ElementTree as ET
    specs = [("marathon2", "marathon-test-seq2-nuc.tgz", "marathon_2_2d.xml", "marathon"), ("marathon3", "marathon-test-seq3-nuc.tgz", "marathon_3_2d.xml", "marathon"),
             ("marathon4", "marathon-test-seq4-nuc.tgz", "marathon_4_2d.xml", "marathon"),
             ("atrium_orange", "atrium-test-orange-nuc.tgz", "atrium_orange_2d.xml", "atrium"), ("atrium_red", "atrium-test-red-nuc.tgz", "atrium_red_2d.xml", "atrium"),
             ("lab1_green", "lab1-test-seq1-green.tgz", "lab1-green-2d.xml", "lab"), ("lab1_orange", "lab1-test-seq1-orange.tgz", "lab1-orange-2d.xml", "lab"),
             ("lab1_red", "lab1-test-seq1-red.tgz", "lab1-red-2d.xml", "lab")]
    vids = []
    for name, tgz, xf, site in specs:
        x = f"{RAW}/butiv/x/{name}"
        if not os.path.exists(f"{x}/.done"):
            os.makedirs(x, exist_ok=True); tarfile.open(f"{RAW}/butiv/raw/{tgz}").extractall(x); open(f"{x}/.done", "w").write("ok")
        png = {int(re.findall(r"(\d+)", os.path.basename(p))[-1]): p for p in glob.glob(f"{x}/**/*.png", recursive=True)}
        A = {}
        for fr in ET.parse(f"{RAW}/butiv/ann/{xf}").getroot().iter("frame"):
            A[int(fr.get("number"))] = [[float(o.get("x1")), float(o.get("y1")), float(o.get("x2")), float(o.get("y2"))]
                                        for o in fr.iter("object") if o.get("category", "people") == "people"]
        off = 0 if set(A) <= set(png) else 1 if {f - 1 for f in A} <= set(png) else None
        if off is None:                                     # Atrium and Lab: images numbered by camera time stamp; frame k = k-th image
            assert len(png) == len(A) and sorted(A) == list(range(1, len(A) + 1)), (name, min(png), max(png), min(A), max(A), len(png), len(A))
            srt = [png[i] for i in sorted(png)]; get = lambda f: srt[f - 1]; off = "order"
        else: get = lambda f: png[f - off]
        ims = {}
        for f in A:
            dst = f"{RAW}/butiv/jpg/{name}/{f:06d}.jpg"; ims[f] = (get(f), dst)
        vids.append((name, ims, A, set(A), site)); print("butiv", name, "frames", len(A), "images", len(png), "offset", off, flush=True)
    return vids

if __name__ == "__main__":
    if sys.argv[1] == "pipeline":
        sys.path.insert(0, HERE); pipeline(int(sys.argv[2]) if len(sys.argv) > 2 else 2); sys.exit()
    man = {}
    if "periurban" in sys.argv[1:]: man.update(build("periurban", periurban(), 7001, 1))
    if "osu" in sys.argv[1:]: man.update(build("osu", osu(), 6001, 1))
    if "butiv" in sys.argv[1:]: man.update(build("butiv", butiv(), 5001, 5))
    mf = f"{OUT}/manifest.json"; old = json.load(open(mf)); assert not set(man) & set(k for k in old if old[k]["dataset"] not in ("periurban", "osu", "butiv"))
    old.update(man); json.dump(old, open(mf + ".tmp", "w"), indent=1); os.replace(mf + ".tmp", mf); print("B23_BUILD_DONE", len(old))
