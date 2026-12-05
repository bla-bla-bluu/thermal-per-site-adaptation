"""Selection rules for FLIX compared on the gap window only (results/b27_dev.json, made by b27_flix2.py dev and merge).
Every rule chooses, per recording, video or sequence and seed, a variant (ft: interpolate theta0 with theta_ft; soup: with
the uniform soup of theta_ft and the fold models) and a weight lam from the cross-fitted scores on the labelled frames
alone; the gap window then measures the deployed model. Writes results/b27_rules_dev.json and, for the rule named on
the command line, results/b27_rule.json (the input of b27_flix2.py test). Usage: flix2_rules.py [rule]"""
import os, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

R = Path(os.environ.get("JROOT", Path(__file__).resolve().parent.parent)) / "results"
G5 = ("0.0", "0.25", "0.5", "0.75", "1.0")
G13 = ("0.0", "0.1", "0.2", "0.25", "0.3", "0.4", "0.5", "0.6", "0.7", "0.75", "0.8", "0.9", "1.0")
PAIRS = {20: 3, 11: 10, 19: 18}                     # second recording of a place -> first (one scene)

def ap101(rec, prec):
    if len(rec) == 0: return 0.0
    mrec = np.concatenate(([0.0], rec, [rec[-1]], [1.0])); mpre = np.concatenate(([1.0], prec, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre))); x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))

def ap_idx(fm, ngt, idx):
    if len(idx) == 0: return 0.0
    conf = np.concatenate([np.asarray(fm[i][0], float) for i in idx]); tp = np.concatenate([np.asarray(fm[i][1], float) for i in idx])
    o = np.argsort(-conf, kind="stable"); t = tp[o]; ctp = np.cumsum(t); cfp = np.cumsum(1 - t)
    return 100 * ap101(ctp / max(int(np.asarray(ngt)[idx].sum()), 1), ctp / np.maximum(ctp + cfp, 1e-9))

def unit(e, emani):
    g, sid = e["g"], e["sid"]
    if g in ("nano", "v8s", "v8m", "coco"): return ("rec", PAIRS.get(sid, sid))
    if g == "ext": return ("ext", emani[str(sid)].get("site", str(sid)))
    return (g, sid)

def main(choose=None):
    D = json.loads((R / "b27_dev.json").read_text()); emani = json.loads((R / "ext_manifest.json").read_text())
    E = {k: e for k, e in D.items() if e.get("nG", 0) > 0 and "gap" in e}
    for e in E.values():
        fm = {l: v[0] for l, v in e["V"].items()}; ngt = e["V"]["0.0"][1]; e["S"] = {l: ap_idx(fm[l], ngt, np.arange(e["nV"])) for l in G13}
        e["unit"] = unit(e, emani)
    units = sorted({e["unit"] for e in E.values()}, key=str)
    def mean_S_excl(u, grid):
        return {l: np.mean([e["S"][l] for e in E.values() if e["unit"] != u]) for l in grid}
    excl = {u: mean_S_excl(u, G13) for u in units}
    def pick(e, grid, kappa=0.0):
        sc = {l: e["S"][l] + (kappa * excl[e["unit"]][l] if kappa != np.inf else excl[e["unit"]][l]) for l in grid}
        return max(grid, key=lambda l: (round(sc[l], 6), float(l)))
    rules = {"fine-tuning (lam=1)": lambda e: ("ft", "1.0"), "FLIX v1 (5 weights)": lambda e: ("ft", pick(e, G5)),
             "FLIX, 13 weights": lambda e: ("ft", pick(e, G13)), "FLIX soup, 5 weights": lambda e: ("soup", pick(e, G5)),
             "FLIX soup, 13 weights": lambda e: ("soup", pick(e, G13)), "soup, lam=1": lambda e: ("soup", "1.0")}
    for lam in ("0.5", "0.75", "0.8", "0.9"): rules[f"fixed lam={lam}"] = (lambda l: lambda e: ("ft", l))(lam)
    for kap in (0.5, 1.0, 2.0, 4.0, np.inf):
        for var, grid, gn in (("ft", G13, "13"), ("soup", G13, "13"), ("soup", G5, "5")):
            rules[f"FLIX {var}, {gn} weights, shrink {kap}"] = (lambda v, g_, k: lambda e: (v, pick(e, g_, k)))(var, grid, kap)
    res = {}
    for nm, rule in rules.items():
        per = {}
        for k, e in E.items():
            v, l = rule(e); ap = e["gap"][v][l]; per[k] = (v, l, ap)
        U = {u: np.mean([per[k][2] - E[k]["gap"]["ft"]["1.0"] for k in E if E[k]["unit"] == u]) for u in units}
        d = np.array(list(U.values())); harm = sum(per[k][2] < E[k]["gap_base"] - 2 for k in E)
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        res[nm] = {"mean_gap": float(np.mean([x[2] for x in per.values()])), "vs_ft_units": float(d.mean()), "p_vs_ft": float(p),
                   "units_better": int((d > 0).sum()), "units_worse": int((d < 0).sum()), "harm_runs": int(harm), "runs": len(per)}
    base_m = float(np.mean([e["gap_base"] for e in E.values()]))
    print(f"dev items {len(E)} units {len(units)}; source mean gap AP {base_m:.1f}")
    for nm, r in sorted(res.items(), key=lambda kv: -kv[1]["vs_ft_units"]):
        print(f"{nm:42s} gap {r['mean_gap']:.2f}  vs ft {r['vs_ft_units']:+.2f} (better {r['units_better']}, worse {r['units_worse']}, p {r['p_vs_ft']:.3f})  harm {r['harm_runs']}")
    (R / "b27_rules_dev.json").write_text(json.dumps(res, indent=1))
    if choose:
        rule = rules[choose]; D_all = D; out = {}
        for k, e in D_all.items():
            fm = {l: v[0] for l, v in e["V"].items()}; ngt = e["V"]["0.0"][1]
            e["S"] = {l: ap_idx(fm[l], ngt, np.arange(e["nV"])) for l in G13}; e["unit"] = unit(e, emani)
            if e["unit"] not in excl: excl[e["unit"]] = mean_S_excl(e["unit"], G13)
            v, l = rule(e); out[k] = {"flix2": [v, float(l)]}
        (R / "b27_rule.json").write_text(json.dumps(out, indent=1)); print("rule written:", choose, len(out))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
