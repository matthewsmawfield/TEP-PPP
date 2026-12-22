"""Cross the target and reference products on identical stations and epochs.

Run after Step 48 with its station caches in place. The two input clocks
use the same five-minute samples, one-hour endpoints and fitted trends.
The SPP proxy is an estimated clock, not independent oscillator truth.
"""
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.steps import step_48_three_satellite as replay
from scripts.steps.step_55_dense_outage_prediction import load_day


def matched(doy):
    folder = replay.CACHE / "stations" / replay._station_version(doy)
    stations = sorted({p.name[:4] for p in (replay.OBS_DIR / str(doy)).glob("*_MO.crx.gz")})
    prior = replay._load_phase_gram_prev_day(doy-1, stations)
    all_names, times, clocks, _ = load_day(f"2024{doy:03d}")
    names = sorted(n for n in prior["names"] if n in all_names and
                   (folder / f"{n}_{doy}.pkl").exists())
    xyz, spp = [], []
    for n in names:
        with (folder / f"{n}_{doy}.pkl").open("rb") as handle:
            data = replay._detrend_and_dejump(pickle.load(handle))
        xyz.append(next(v["truth"] for k, v in data.items() if isinstance(k, (int, np.integer))))
        spp.append([data.get(int(t), {}).get("clk_dejump", np.nan) for t in times])
    cubes = np.stack([clocks[:, [all_names.index(n) for n in names]], np.array(spp).T])
    return names, np.array(xyz), prior, cubes


def day_rows(doy):
    names, xyz, prior, x = matched(doy)
    # One origin per UTC half hour. Use exactly the same support for every arm.
    for i in range(30, len(x[0])-12, 6):
        pre = x[:, i-24:i+1, :]
        end = x[:, i+12, :]
        use = np.isfinite(pre).all(axis=(0, 1)) & np.isfinite(end).all(axis=0)
        if use.sum() < 7:
            continue
        for size in (7, 25):
            y = pre[:, -size:, :]
            t = np.arange(1-size, 1, dtype=float)
            tc = t - t.mean()
            slope = (tc[None, :, None]*y).sum(axis=1) / (tc@tc)
            level = y.mean(axis=1) - slope*t.mean()
            residual = y - level[:, None] - slope[:, None]*t[None, :, None]
            anchor = residual[:, -1]
            truth = end - level - 12*slope
            changes = end - y[:, -1]
            for b in np.flatnonzero(use):
                refs = np.flatnonzero(use & (np.arange(len(names)) != b))
                def predict(v):
                    return replay._krige_phase_gram(
                        xyz[b], xyz[refs], v[refs], [names[j] for j in refs], names[b],
                        prior, lam=replay.PHASE_LAMBDA_KM_S56, nug=replay.PHASE_NUGGET_S56)[0]
                # Hold the temporal model fixed and vary only the reference observable.
                absolute = [predict(v) for v in truth]
                raw = [predict(v) for v in changes]
                for j, target in enumerate(("archive", "spp")):
                    r = residual[j, :, b]
                    phi = np.clip((r[1:] @ r[:-1]) / max(1e-12, r[:-1] @ r[:-1]), -.999, .999)
                    error = anchor[j, b] - truth[j, b]
                    yield (size-1)*5, target, {
                        "persistence": error, "ar1": r[-1]*phi**12 - truth[j, b],
                        "local_trend": -truth[j, b],
                        "absolute_archive": absolute[0]-truth[j, b],
                        "absolute_spp": absolute[1]-truth[j, b],
                        "change_archive": error+raw[0], "change_spp": error+raw[1],
                    }


def main():
    groups = defaultdict(lambda: defaultdict(list))
    for d in replay.DAYS:
        for minutes, target, errors in day_rows(d):
            for k, v in errors.items():
                groups[f"{minutes}min_{target}"][k].append(float(v))
    results = {}
    for group, errors in groups.items():
        a = {k: np.asarray(v) for k, v in errors.items()}
        results[group] = {
            "n": len(a["ar1"]),
            "rms_m": {k: float(np.sqrt(np.mean(v*v))) for k, v in a.items()},
            "absolute_archive_vs_target_residual_correlation": float(np.corrcoef(
                a["absolute_archive"] - a["local_trend"], -a["local_trend"])[0, 1]),
            "archive_change_vs_needed_correction_correlation": float(np.corrcoef(
                a["change_archive"] - a["persistence"], -a["persistence"])[0, 1]),
        }
    out = {"days": replay.DAYS, "horizon_s": 3600, "sampling_s": 300,
           "origin_stride_s": 1800, "by_history_and_target": results}
    (replay.OUT / "step_48_clock_transfer.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
