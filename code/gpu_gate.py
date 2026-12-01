"""Shared launch gate for training runs on a GPU used by other jobs: a run starts only when the GPU has the memory it may
need plus a margin, and one launch at a time across all schedulers (file lock), with a pause after each launch so that
the new run's memory is visible before the next check. The margin can be changed while schedulers run (MARGIN file)."""
import os, time, fcntl, subprocess
J = os.environ.get("JROOT", "/path/to/work"); LOCK = f"{J}/logs/gpu_launch.lock"; MARGIN = f"{J}/logs/gpu_margin.txt"

def free_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        return float(out.split()[0]) / 1024
    except Exception:
        return 0.0

def margin(default=1.0):
    try: return float(open(MARGIN).read())
    except Exception: return default

def hold(on):
    """A priority scheduler marks itself while it has runs to start; others then start nothing (see try_launch)."""
    f = f"{J}/logs/gpu_hold_{os.getpid()}"
    if on: open(f, "w").write("hold")
    elif os.path.exists(f): os.remove(f)

def held_by_other():
    import glob
    for f in glob.glob(f"{J}/logs/gpu_hold_*"):
        pid = int(f.rsplit("_", 1)[1])
        if pid == os.getpid(): continue
        try: os.kill(pid, 0); return True
        except OSError: os.remove(f)                       # stale mark of a finished scheduler
    return False

def try_launch(cmd, log, need, cwd=J, settle=90, priority=False):
    """Popen(cmd) if need + margin GB are free, else None; holds the lock while the new run starts. Without priority,
    nothing starts while a priority scheduler holds the GPU."""
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    if not priority and held_by_other(): return None
    with open(LOCK, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fg = free_gb()
        if fg < need + margin(): return None
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd=cwd)
        time.sleep(settle if fg < 3 * (need + margin()) + 4 else 25)     # short pause when the GPU is nearly free
        return p
