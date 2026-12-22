"""Compare clock estimators on the same Step 48 full-sky observations.

The free-position fits are sensitivity tests, not an RTKLIB reproduction.
All fits share the Step 48 prefit model and elevation weights. Compare
five-minute differences to remove arbitrary constant clock offsets.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.steps import step_48_three_satellite as step
from scripts.steps.step_55_dense_outage_prediction import load_day


def estimates(rec):
    los, elevation, obs, wet = (np.asarray(col) for col in zip(*rec["recs"]))
    unit = np.ones(len(obs))
    w = np.sin(np.radians(elevation))

    def fit(mask, *columns):
        design = np.column_stack([unit, *columns])[mask] * w[mask, None]
        if len(design) < design.shape[1]+1:
            return np.nan
        return np.linalg.lstsq(design, (obs*w)[mask], rcond=None)[0][0]

    all_obs = elevation >= 10.
    return [rec["clk"], fit(all_obs, wet), fit(all_obs), fit(all_obs, los),
            fit(elevation >= 15., los), fit(all_obs, los, wet), rec["zwd"]]


def main():
    labels = ["archive", "step48", "refit_step48", "clock_only",
              "clock_xyz", "clock_xyz_15deg", "clock_xyz_wet", "wet_delay"]
    batches = []
    for day in step.DAYS:
        names, times, archive, _ = load_day(f"2024{day:03}")
        folder = step.CACHE / "stations" / step._station_version(day)
        for n, name in enumerate(names):
            path = folder / f"{name}_{day}.pkl"
            if not path.exists():
                continue
            with path.open("rb") as fh:
                station = pickle.load(fh)
            series = np.full((len(times), len(labels)), np.nan)
            series[:, 0] = archive[:, n]
            for i, t in enumerate(times):
                if int(t) in station:
                    series[i, 1:] = estimates(station[int(t)])
            diff = np.diff(series, axis=0)
            batches.append(diff[np.all(np.isfinite(diff), axis=1)])
    x = np.vstack(batches)
    raw = np.corrcoef(x.T)
    # Average ranks handle ties, while reducing sensitivity to isolated resets.
    from scipy.stats import spearmanr
    rank = spearmanr(x, axis=0).statistic
    result = {"n_station_days": len(batches), "n_common_increments": len(x),
              "max_clock_refit_error_m": float(np.max(abs(x[:, 1]-x[:, 2]))),
              "median_absolute_increment_m": dict(zip(labels, np.median(abs(x), axis=0).tolist())),
              "archive_pearson": dict(zip(labels, raw[0].tolist())),
              "archive_spearman": dict(zip(labels, rank[0].tolist())),
              "step48_spearman": dict(zip(labels, rank[1].tolist()))}
    print(json.dumps(result, indent=2))
    (step.OUT / "step_48_clock_observable.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
