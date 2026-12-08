"""Decision analysis for LT1 to LT4, from the per-run evaluations written by lt1.py.

Protocol: docs/test-time-looping/protocol.md. Runnable on its own, for example after merging
the output folders of several jobs into one:

    python -m looped_transolver.lt_analysis --run DIR --config configs/lt1.json

Error arrays are [seeds, cases]. Seeds are paired across arms (same initialisation, batch
order and loop draws) and test cases are shared across levels, so every comparison uses the
hierarchical paired bootstrap from LT0 (seeds, then whole cases).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .contrast import levels
from .lt0 import bootstrap, spearman


def level_name(c, g):
    return f"c{c:g}_g{g}"


def load(run_dir, cfg):
    """on[arm][level][k], off[arm][level] -> [seeds, cases, K], delta likewise."""
    on, off, delta, missing = {}, {}, {}, {}
    for arm in cfg["arms"]:
        paths = [run_dir / "evals" / f"{arm}_seed{s}.npz" for s in cfg["seeds"]]
        absent = [p.name for p in paths if not p.exists()]
        if absent:
            missing[arm] = absent
            continue
        files = [np.load(p) for p in paths]
        counts = [int(k) for k in files[0]["on_counts"]]
        names = sorted({key.split("/")[1] for key in files[0].files if key.startswith("off/")})
        on[arm] = {n: {k: np.stack([f[f"on/{n}/{k}"] for f in files]) for k in counts} for n in names}
        off[arm] = {n: np.stack([f[f"off/{n}"] for f in files]) for n in names}
        if f"delta/{names[0]}" in files[0].files:
            delta[arm] = {n: np.stack([f[f"delta/{n}"] for f in files]) for n in names}
    return on, off, delta, missing


def ratio_gain(a, b):
    """Relative improvement of b over a: 1 - mean(b) / mean(a)."""
    return lambda d: 1 - d[b].mean() / d[a].mean()


def judge(point, low, high, support, contradict):
    if support(point, low, high):
        return "supported"
    if contradict(point, low, high):
        return "contradicted"
    return "inconclusive"


def lt1(on, cfg, in_dist):
    out = {}
    for arm in [a for a in cfg["lt1_arms"] if a in on]:
        e = on[arm][in_dist]
        gain = bootstrap(ratio_gain("a", "b"), {"a": e[4], "b": e[16]})
        drift = bootstrap(lambda d: d["c"].mean() / d["b"].mean() - 1, {"b": e[16], "c": e[64]})
        verdict = judge(gain["point"], gain["low"], gain["high"],
                        lambda p, lo, hi: p >= cfg["lt1_gain"] and lo > 0 and drift["point"] <= cfg["lt1_drift_ok"],
                        lambda p, lo, hi: hi < 0 or drift["point"] > cfg["lt1_drift_bad"])
        out[arm] = {"gain_4_to_16": gain, "change_16_to_64": drift, "decision": verdict,
                    "error_by_loops": {k: float(v.mean()) for k, v in e.items()}}
    if "U8" in on:  # exploratory capacity check: looped at its training maximum vs the untied control
        u8 = on["U8"][in_dist][8]
        out["versus_untied_in_distribution"] = {
            arm: bootstrap(ratio_gain("u", "l"), {"u": u8, "l": on[arm][in_dist][8]})
            for arm in cfg["lt1_arms"] if arm in on}
    return out


def matched_baseline(on, flop_table, arm, level, loops, baselines):
    """For each published baseline, its largest iteration count whose forward FLOPs do not
    exceed the looped arm's at `loops`; returns the better baseline at that budget."""
    budget = flop_table[arm][str(loops)]
    best = None
    for b in baselines:
        fits = [int(k) for k, f in flop_table[b].items() if f <= budget and int(k) in on[b][level]]
        k = max(fits) if fits else min(int(k) for k in flop_table[b])
        candidate = {"arm": b, "loops": k, "flops": flop_table[b][str(k)], "within_budget": bool(fits),
                     "mean_error": float(on[b][level][k].mean())}
        if best is None or candidate["mean_error"] < best["mean_error"]:
            best = candidate
    return best, budget


def lt2(on, cfg, flop_table, g0):
    primary, control, loops = cfg["lt2_arm"], "U8", cfg["headline_loops"]
    out = {"headline_level": level_name(cfg["headline_contrast"], g0), "levels": {}}
    if primary not in on or control not in on:
        out["decision"] = "not evaluated: arms missing"
        return out
    names = [level_name(c, g0) for c in cfg["test_contrasts"]]
    for name in names:
        row = {}
        for arm in [primary] + cfg.get("lt2_secondary_arms", []):
            if arm in on:
                row[arm] = bootstrap(ratio_gain("u", "l"), {"u": on[control][name][8], "l": on[arm][name][loops]})
        out["levels"][name] = {"improvement_over_untied": row,
                               "mean_error": {a: {k: float(v.mean()) for k, v in on[a][name].items()} for a in on}}
    head = out["levels"][out["headline_level"]]["improvement_over_untied"][primary]
    out["H2a"] = judge(head["point"], head["low"], head["high"],
                       lambda p, lo, hi: p >= cfg["h2a_support"] and lo > 0,
                       lambda p, lo, hi: hi < cfg["h2a_contradict"] or p < 0)
    baselines = [a for a, s in cfg["arms"].items() if s["kind"] == "baseline" and a in on and a in flop_table]
    if baselines and primary in flop_table:
        best, budget = matched_baseline(on, flop_table, primary, out["headline_level"], loops, baselines)
        gain = bootstrap(ratio_gain("b", "l"), {"b": on[best["arm"]][out["headline_level"]][best["loops"]],
                                                 "l": on[primary][out["headline_level"]][loops]})
        out["H2b"] = {"baseline": best, "looped_flops": budget, "improvement": gain,
                      "decision": judge(gain["point"], gain["low"], gain["high"],
                                        lambda p, lo, hi: p >= cfg["h2b_support"] and lo > 0,
                                        lambda p, lo, hi: p <= 0)}
    else:
        out["H2b"] = {"decision": "not evaluated: no baseline results"}
    best_loops = {n: min(on[primary][n], key=lambda k: on[primary][n][k].mean()) for n in names}
    out["best_loops_by_contrast"] = best_loops
    out["best_loops_rise_with_contrast"] = bool(all(a <= b for a, b in zip(list(best_loops.values()),
                                                                            list(best_loops.values())[1:])))
    return out


def lt3(on, cfg, in_dist, headline):
    arms = cfg["lt3_arms"]  # control, inject only, random only, both
    if not all(a in on for a in arms.values()):
        return {"decision": "not evaluated: arms missing"}
    gain = lambda arm, n: (lambda d: 1 - d[f"{arm}32"].mean() / d[f"{arm}4"].mean())
    out = {"gains": {}, "differences": {}}
    for n in (in_dist, headline):
        data = {f"{a}{k}": on[a][n][k] for a in arms.values() for k in (4, 32)}
        out["gains"][n] = {a: bootstrap(gain(a, n), data) for a in arms.values()}
        both = arms["both"]
        out["differences"][n] = {
            a: bootstrap(lambda d, a=a: gain(both, n)(d) - gain(a, n)(d), data)
            for a in (arms["inject_only"], arms["random_only"])}
    control = arms["control"]
    degrade = bootstrap(lambda d: d["b"].mean() / d["a"].mean() - 1,
                        {"a": on[control][in_dist][4], "b": on[control][in_dist][32]})
    out["control_change_4_to_32"] = degrade
    diffs = [d for by in out["differences"].values() for d in by.values()]
    if all(d["low"] > 0 for d in diffs) and degrade["low"] > 0:
        out["decision"] = "supported"
    elif any(abs(d["point"]) < cfg["lt3_margin"] and d["low"] <= 0 <= d["high"] for d in diffs):
        out["decision"] = "contradicted: a single change matches the combination"
    else:
        out["decision"] = "inconclusive: report main effects and interaction"
    return out


def first_settled(delta, tau):
    """Loops to convergence per [seed, case]: first loop whose relative change is below tau;
    the trace length if it never is."""
    below = delta < tau
    return np.where(below.any(-1), below.argmax(-1) + 1, delta.shape[-1])


def lt4(off, delta, cg, cfg, names, g0):
    out = {}
    cap = cfg["headline_loops"]
    taus = 10.0 ** np.linspace(-1, -5, 41)
    for arm in [a for a in cfg["lt4_arms"] if a in delta]:
        val_err, val_delta = off[arm]["val"], delta[arm]["val"]
        reference = val_err[..., cap - 1].mean()
        allowed = reference * (1 + cfg["early_exit_tolerance"])
        tau = next((t for t in taus if np.take_along_axis(
            val_err, first_settled(val_delta, t)[..., None] - 1, -1).mean() <= allowed), None)
        if tau is None:
            out[arm] = {"decision": "not evaluated: no threshold meets the early-exit tolerance"}
            continue
        k = {n: first_settled(delta[arm][n], tau) for n in names}
        kstar = np.concatenate([k[n].mean(0) for n in names])
        iterations = np.concatenate([cg[n] for n in names])
        rho = spearman(kstar, iterations)
        rng, n_cases = np.random.default_rng(0), len(cg[names[0]])
        reps = []
        for _ in range(2000):
            idx = rng.integers(0, n_cases, n_cases)
            reps.append(spearman(np.concatenate([k[n].mean(0)[idx] for n in names]),
                                 np.concatenate([cg[n][idx] for n in names])))
        low, high = np.percentile(reps, [2.5, 97.5])
        contrast_levels = [level_name(c, g0) for c in cfg["test_contrasts"]]
        medians = {n: float(np.median(k[n])) for n in contrast_levels}
        monotone = all(a <= b for a, b in zip(list(medians.values()), list(medians.values())[1:]))
        early = {n: {"mean_loops": float(k[n].mean()),
                     "error": float(np.take_along_axis(off[arm][n], k[n][..., None] - 1, -1).mean()),
                     "error_at_cap": float(off[arm][n][..., cap - 1].mean()),
                     "never_settled": float((k[n] == delta[arm][n].shape[-1]).mean())} for n in names}
        decision = judge(rho, low, high,
                         lambda p, lo, hi: p >= cfg["lt4_support"] and lo > cfg["lt4_support_low"] and monotone,
                         lambda p, lo, hi: lo <= 0 <= hi or p < cfg["lt4_contradict"])
        out[arm] = {"tau": float(tau), "spearman": {"point": rho, "low": float(low), "high": float(high)},
                    "median_loops_by_contrast": medians, "monotone": bool(monotone), "early_exit": early,
                    "decision": decision}
    return out


def analyze_dir(run_dir, cfg):
    run_dir = Path(run_dir)
    on, off, delta, missing = load(run_dir, cfg)
    with np.load(run_dir / "cg_iterations.npz") as f:
        cg = {k: f[k] for k in f.files}
    flops_path = run_dir / "flops.json"
    flop_table = json.loads(flops_path.read_text()) if flops_path.exists() else {}
    g0 = cfg["test_grids"][0]
    in_dist = level_name(cfg["test_contrasts"][0], g0)
    headline = level_name(cfg["headline_contrast"], g0)
    names = [n for n, _, _ in levels(cfg)]
    summary = {"missing_runs": missing, "flops": flop_table,
               "mean_error": {a: {n: {k: float(v.mean()) for k, v in by.items()} for n, by in on[a].items()}
                              for a in on},
               "LT1": lt1(on, cfg, in_dist), "LT2": lt2(on, cfg, flop_table, g0),
               "LT3": lt3(on, cfg, in_dist, headline), "LT4": lt4(off, delta, cg, cfg, names, g0)}
    primary = cfg["lt1_arms"][0]
    summary["decisions"] = {
        "LT1": summary["LT1"].get(primary, {}).get("decision", "not evaluated"),
        "LT2 H2a": summary["LT2"].get("H2a", summary["LT2"].get("decision")),
        "LT2 H2b": summary["LT2"]["H2b"]["decision"],
        "LT3": summary["LT3"]["decision"],
        "LT4": {a: r["decision"] for a, r in summary["LT4"].items()},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    summary = analyze_dir(args.run, json.loads(args.config.read_text()))
    print(json.dumps(summary["decisions"], indent=2))


if __name__ == "__main__":
    main()
