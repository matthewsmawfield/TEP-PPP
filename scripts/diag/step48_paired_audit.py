"""Verify identical support and decompose Step 48 errors on cached predictions."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.steps import step_48_three_satellite as step

POSITION = ("blind_persistence", "blind_ar1", "tep_blind_phase_s56", "tep_blind_held",
            "tep_blind_spp_innovation", "tep_blind_ivw_ar1", "tep_blind_phase_wide",
            "tep_blind_phase_wide_s56", "blind_knn", "blind_idw")
CLOCK = ("persistence", "ar1", "tep_phase_gram", "tep_blind_held",
         "tep_blind_spp_innovation", "tep_ivw_ar1")


def joined(cell, methods, field):
    data = {}
    for name in methods:
        keys = cell[name]["key"]
        if len(keys) != len(cell[name][field]) or len(set(keys)) != len(keys):
            raise ValueError(f"Invalid keys in {name}")
        data[name] = dict(zip(keys, cell[name][field]))
    keys = sorted(set.intersection(*(set(m) for m in data.values())))
    return keys, np.array([[data[name][k] for name in methods] for k in keys])


def rms(a):
    return np.sqrt(np.mean(a*a, axis=0))


def describe(x, names):
    return {"n": len(x), "rms_m": dict(zip(names, rms(x).tolist())),
            "phase_beats_ar1_fraction": float(np.mean(abs(x[:, 2]) < abs(x[:, 1]))),
            "phase_beats_persistence_fraction": float(np.mean(abs(x[:, 2]) < abs(x[:, 0])))}


def main():
    run = json.loads((step.OUT/"step_48_position_replay_corrected.json").read_text())
    folder = step.CACHE / "day_partials" / run["checkpoint"]
    positions, clocks, origins = [], [], []
    out = {"checkpoint": run["checkpoint"], "by_day": {}}
    for tag in run["days"]:
        with (folder / f"day_{int(tag[-3:])}.pkl").open("rb") as handle:
            day = pickle.load(handle)
        if json.loads(day["fingerprint"]) != run["configuration"]:
            raise ValueError("Checkpoint mismatch")
        pk, pos = joined(day["acc"][3, 3600], POSITION, "err")
        ck, clk = joined(day["clock_acc"][3600], CLOCK, "serr")
        positions.append(pos)
        clocks.append(clk)
        origins.extend(k[3] for k in pk)
        out["by_day"][tag] = describe(pos, POSITION)
    x, y = np.vstack(positions), np.vstack(clocks)
    out["positions"] = describe(x, POSITION)
    out["clock"] = describe(y, CLOCK)
    for t in sorted(set(origins)):
        out[f"start_{int(t)}"] = describe(x[np.array(origins)==t], POSITION)
    p = y[:, 0]
    c = y[:, 2] - p
    nonzero = np.abs(c) > 1e-8
    weights = (y[nonzero, CLOCK.index("tep_ivw_ar1")] - y[nonzero, 1]) / c[nonzero]
    out["ar1_blend"] = {
        "n_identifiable": len(weights),
        "zero_fraction": float(np.mean(weights == 0)),
        "mean_weight": float(np.mean(weights)),
        "p90_weight": float(np.percentile(weights, 90))}
    out["phase_correction"] = {
        "rms_m": float(rms(c)), "correlation_with_required_change": float(np.corrcoef(c, -p)[0, 1]),
        "squared_contribution_m2": float(np.mean(c*c)),
        "cross_term_m2": float(2*np.mean(p*c)),
        "excess_clock_mse_m2": float(np.mean(y[:, 2]**2-p**2)),
        "descriptive_least_squares_weight": float(-np.mean(p*c)/np.mean(c*c))}
    # Resample whole days together. Seven clusters limit inferential precision.
    rng = np.random.default_rng(20261222)
    sample = rng.integers(0, len(positions), (10000, len(positions)))
    sums = np.array([(v*v).sum(axis=0) for v in positions])[sample].sum(axis=1)
    out["phase_3d_rms_excess_pct_day_bootstrap_95"] = {
        POSITION[i]: np.percentile(100*(np.sqrt(sums[:, 2]/sums[:, i])-1), [2.5, 97.5]).tolist()
        for i in (0, 1)}
    print(json.dumps({k: v for k, v in out.items() if k != "by_day"}, indent=2))
    (step.OUT/"step_48_paired_audit.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
