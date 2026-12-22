"""Exploratory same-domain SPP priors for the one-hour Step 48 windows.

Fit each receiver on its own pre-gap SPP history. Compare a shared phase
predictor, distance kernel, simple mean and temporal controls on identical
epochs. Keep the ZWD estimate fixed to the last 30 minutes across arms.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import argparse
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.steps import step_48_three_satellite as step


def clock_value(rec, wet, fixed):
    if not fixed:
        return rec["clk"]
    # Estimate the clock intercept conditional on the wet-delay prior
    # used in the three-satellite solve, at the same station and origin.
    _, el, raw, mapping = map(np.asarray, zip(*rec["recs"]))
    return float(np.average(raw - mapping*wet, weights=np.sin(np.radians(el))**2))


def previous_spp_gram(doy, names, fixed):
    """Same observable on the previous day only, with a regular 30 s grid."""
    folder = step.CACHE / "stations" / step._station_version(doy-1)
    cols = []
    for n in names:
        with (folder / f"{n}_{doy-1}.pkl").open("rb") as stream:
            records = pickle.load(stream)
        t = np.array(sorted(k for k in records if isinstance(k, (int, np.integer))))
        z = np.median([records[k]["zwd"] for k in t])
        y = np.array([clock_value(records[k], z, fixed) for k in t])
        clean = step._repair_clock_jumps(y)[0]
        grid = np.arange(900, 85200, 30)
        if len(np.intersect1d(t, grid)) < .95*len(grid):
            raise ValueError(f"Insufficient previous-day coverage for {n}")
        cols.append(np.interp(grid, t, clean))
    # SP3 edge padding leaves 84,300 s. Start at its first resolvable bin.
    gram = step.spectral_phase_gram(np.column_stack(cols), 30., f_lo_hz=1./(30.*len(grid)))["predictive_gram"]
    return {"gram": gram, "name_to_idx": {n: i for i, n in enumerate(names)}}


def score_day(job):
    doy, fixed, expanded = job
    rng = np.random.default_rng(20260948 + 977*doy)
    folder = step.CACHE / "stations" / step._station_version(doy)
    cand = sorted({p.name[:4] for p in (step.OBS_DIR / str(doy)).glob("*_MO.crx.gz")})
    prior = step._load_phase_gram_prev_day(doy-1, cand)
    data = {}
    xyz = {}
    for n in sorted(prior["names"]):
        path = folder / f"{n}_{doy}.pkl"
        if path.exists():
            with path.open("rb") as stream:
                data[n] = pickle.load(stream)
            xyz[n] = next(r["truth"] for r in data[n].values() if "truth" in r)
    grid = step._grid_for_day(doy, step._sp3(doy), step._clk(doy))
    rows = []
    starts = {}
    for name in data:
        starts[name] = step._blind_init_pos(xyz[name], step.BLIND_OFFSET_KM, rng)
        step._blind_init_positions(xyz[name], step.BLIND_OFFSET_KM, step.MULTISTART_N, rng)
    if expanded:
        same_prior = previous_spp_gram(doy, list(data), fixed)
        precise = step._load_precise_clocks_for_day(doy, list(data))
    origins = range(2700, 86400-3600, 7200) if expanded else (2700, 45900)
    for origin in origins:
        for duration in ([1800] if expanded or origin == 2700 else [1800, 7200]):
            models = {}
            for name, records in data.items():
                times = np.array(sorted(t for t in records if isinstance(t, (int, np.integer)) and t < origin))
                zwd = np.median([records[t]["zwd"] for t in times if t >= origin-1800])
                clocks = np.array([clock_value(records[t], zwd, fixed) for t in times])
                fit = step._causal_fit(times, clocks, origin)
                if fit is None or fit["clock_unreliable_causal"]:
                    continue
                pre = times[times >= origin-duration]
                if len(pre) < 6:
                    continue
                model = step._recent_clock_model(fit, pre)
                history = fit["hist_dejump"][-len(pre):]
                r = history - [step._recent_clock_predict(model, t) for t in pre]
                x = r - r.mean()
                phi = np.clip(x[1:] @ x[:-1] / (x[:-1] @ x[:-1]+1e-9), -.999, .999)
                models[name] = (fit, model, r.mean(), r[-1], phi, pre[-1], zwd)
            # Sample the middle of each five-minute block in the origin sweep.
            for t in range(origin+(150 if expanded else 0), origin+3600, 300 if expanded else 30):
                base = {n: step._recent_clock_predict_raw(f, m, t)
                        for n, (f, m, *_) in models.items() if t in data[n]}
                residual = {n: clock_value(data[n][t], models[n][-1], fixed)-v for n, v in base.items()}
                for n in base:
                    rec = data[n][t]
                    refs = [q for q in base if q != n]
                    if len(rec["recs"]) < 8 or len(refs) < 6:
                        continue
                    rx = [xyz[q] for q in refs]
                    rv = np.array([residual[q] for q in refs])
                    _, _, avg, last, phi, anchor, zwd = models[n]
                    corrections = {
                        "persistence": last,
                        "ar1": avg+(last-avg)*phi**int((t-anchor)/30),
                        "trend": 0.,
                        "mean": np.mean(rv),
                        "distance": step._krige(xyz[n], rx, rv)[0],
                        "phase": step._krige_phase_gram(
                            xyz[n], rx, rv, refs, n, prior, lam=4200., nug=.35)[0],
                    }
                    if expanded:
                        corrections["spp_phase"] = step._krige_phase_gram(
                            xyz[n], rx, rv, refs, n, same_prior, lam=4200., nug=.35)[0]
                        delta = np.array([step._precise_increment(precise[q], anchor, t)
                                          for q in refs])
                        if not np.isfinite(delta).all():
                            continue
                        corrections["archive_change"] = last + step._krige_phase_gram(
                            xyz[n], rx, delta, refs, n, prior, lam=4200., nug=.35)[0]
                    scores = {}
                    for method, correction in corrections.items():
                        clock = base[n]+correction
                        result = step.spp.solve_spp_nonlinear(
                            list(rec["raw_obs"].items()), grid, float(t), starts[n],
                            clock=clock, clock_sigma=3., zwd=zwd, k=3,
                            elev_mask=step.ELEV_MASK, pdop_max=step.PDOP_MAX)
                        if result is not None:
                            scores[method] = [float(correction-residual[n]),
                                              float(np.linalg.norm(result[0]-xyz[n]))]
                    if len(scores) == len(corrections):
                        rows.append((doy, n, origin, duration, t, scores))
    print(doy, len(rows), flush=True)
    return rows


def summary(rows):
    return {"n_common": len(rows), "rms_m_clock_then_3d": {
        key: np.sqrt(np.mean(np.square([r[-1][key] for r in rows]), axis=0)).tolist()
        for key in rows[0][-1]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-wet", action="store_true")
    parser.add_argument("--expanded", action="store_true",
                        help="Compare previous-day phase products across 12 origins per day")
    args = parser.parse_args()
    fixed, expanded = args.fixed_wet, args.expanded
    days = [d for d in step.DAYS if not expanded or d-1 in step.DAYS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(score_day, [(d, fixed, expanded) for d in days]) for r in batch]
    if expanded:
        out = {"days": days, "fixed_wet_history": fixed, "status": "exploratory",
               "sampling_s": 300, "first_offset_s": 150, "pooled": summary(rows),
               "by_day": {str(d): summary([r for r in rows if r[0] == d]) for d in days},
               "by_origin": {str(t): summary([r for r in rows if r[2] == t])
                             for t in sorted({r[2] for r in rows})}}
        suffix = "fixed" if fixed else "joint"
        (step.OUT / f"step_48_origin_sweep_{suffix}.json").write_text(
            json.dumps(out, indent=2, allow_nan=False)+"\n")
        print(out["pooled"])
        return
    first = [r for r in rows if r[2] == 2700]
    by_duration = [{(r[0], r[1], r[4]): r for r in rows if r[2] == 45900 and r[3] == length}
                   for length in (1800, 7200)]
    keys = sorted(by_duration[0].keys() & by_duration[1].keys())
    afternoon = [[group[k] for k in keys] for group in by_duration]
    out = {"days": step.DAYS, "fixed_wet_history": fixed, "status": "exploratory, same development days",
           "early_30m": summary(first), "late_30m": summary(afternoon[0]),
           "late_120m": summary(afternoon[1]), "both_30m": summary(first+afternoon[0]),
           "both_longest_available": summary(first+afternoon[1])}
    name = "step_48_spp_fixed_wet.json" if fixed else "step_48_spp_replay.json"
    (step.OUT / name.replace(".json", "_geometry.json")).write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
