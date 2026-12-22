"""Matched replay and offline projection of a k=3 prior into position space.

The clock that minimizes linearized position error is a retrospective
diagnostic only. It uses surveyed coordinates and must never feed a forecast.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.steps import step_48_three_satellite as step

ARMS = ("blind_persistence", "blind_ar1", "tep_blind_phase_s56")
CLOCKS = ("persistence", "ar1", "tep_phase_gram")


def load(name, day):
    run = json.loads((step.OUT / f"step_48_{name}.json").read_text())
    with (step.CACHE / "day_partials" / run["checkpoint"] / f"day_{day}.pkl").open("rb") as f:
        part = pickle.load(f)
    if json.loads(part["fingerprint"]) != run["configuration"]:
        raise ValueError("Mismatched replay checkpoint")
    pos, clock = part["acc"][3, 3600], part["clock_acc"][3600]
    keys = pos[ARMS[0]]["key"]
    if not all(pos[n]["key"] == keys for n in ARMS):
        raise ValueError("Use explicit matching for different method availability")
    return (dict(zip(keys, zip(*(pos[n]["err"] for n in ARMS)))),
            [dict(zip(clock[n]["key"], clock[n]["serr"])) for n in CLOCKS])


def day_audit(day):
    old, _ = load("position_replay_corrected", day)
    new, clocks = load("geometry_replay", day)
    common = sorted(old.keys() & new.keys())
    matched = np.array([[old[k], new[k]] for k in common])
    grid = step._grid_for_day(day, step._sp3(day), step._clk(day))
    rng = np.random.default_rng(20260948 + 977*day)
    rows = []
    folder = step.CACHE / "stations" / step._station_version(day)
    for name in sorted({k[1] for k in new}):
        with (folder / f"{name}_{day}.pkl").open("rb") as f:
            records = pickle.load(f)
        truth = next(r["truth"] for r in records.values() if "truth" in r)
        start = step._blind_init_pos(truth, step.BLIND_OFFSET_KM, rng)
        step._blind_init_positions(truth, step.BLIND_OFFSET_KM, step.MULTISTART_N, rng)
        zwd = {}
        for k in new:
            if k[1] != name:
                continue
            origin, t = k[3:5]
            if origin not in zwd:
                zwd[origin] = np.median([r["zwd"] for ps, r in records.items()
                                         if isinstance(ps, (int, np.integer)) and origin-1800 <= ps < origin])
            rec = records[t]
            obs = rec["raw_obs"]
            def top3(rx):
                candidates = []
                for prn in obs:
                    _, _, _, el, ok = step.spp.pseudorange_model(rx, prn, grid, t)
                    if ok and el >= step.ELEV_MASK:
                        candidates.append((el, prn))
                return [prn for _, prn in sorted(candidates, reverse=True)[:3]]
            selected = top3(start)
            changed = set(selected) != set(top3(truth))
            a, r = [], []
            for prn in selected:
                pred, los, wet, _, ok = step.spp.pseudorange_model(truth, prn, grid, t)
                assert ok
                a.append(-los)
                r.append(obs[prn] - pred - rec["clk"] - wet*zwd[origin])
            base = np.linalg.solve(a, r)
            g = np.linalg.solve(a, np.ones(3))
            optimum = (base@g)/(g@g)
            bias = np.array([x[k[:-1]] for x in clocks])
            approx = np.linalg.norm(base - bias[:, None]*g, axis=1)
            rows.append([changed, g@g, optimum, *bias, *approx, *new[k]])
    return matched, len(old), np.array(rows)


def rms(x):
    return np.sqrt(np.mean(x*x, axis=0)).tolist()


def main():
    with ProcessPoolExecutor(max_workers=7) as pool:
        batches = list(pool.map(day_audit, step.DAYS))
    matched = np.vstack([b[0] for b in batches])
    x = np.vstack([b[2] for b in batches])
    changed = x[:, 0].astype(bool)
    sensitivity, optimal, pers, ar1, phase = x[:, 1:6].T
    increment = phase - pers
    out = {
        "arms": ARMS, "old_n": sum(b[1] for b in batches), "new_n": len(x),
        "common_n": len(matched), "common_rms_m_before_after": rms(matched),
        "initial_vs_surveyed_top3_different": int(changed.sum()),
        "different_set_rms_m": rms(x[changed, -3:]), "same_set_rms_m": rms(x[~changed, -3:]),
        "nonlinear_rms_m": rms(x[:, -3:]), "linearized_rms_m": rms(x[:, 6:9]),
        "linearization_discrepancy_rms_m": rms(x[:, 6:9]-x[:, -3:]),
        "clock_to_position_amplification_p50_p95": np.percentile(np.sqrt(sensitivity), [50, 95]).tolist(),
        "phase_increment_vs_required_position_adjustment_corr": float(
            np.corrcoef(increment, optimal-pers)[0, 1]),
        "linearized_excess_vs_persistence_m2": {
            "increment_squared": float(np.mean(sensitivity * increment**2)),
            "interaction": float(np.mean(2*sensitivity * increment * (pers-optimal)))},
        "observed_excess_vs_persistence_m2": float(np.mean(x[:, -1]**2-x[:, -3]**2)),
        "scope": "Offline diagnostics only. No surveyed optimal clock enters predictions."}
    print(json.dumps(out, indent=2))
    (step.OUT/"step_48_geometry_audit.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
