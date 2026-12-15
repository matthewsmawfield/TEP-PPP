#!/usr/bin/env python3
"""Isolated end-to-end validation of the strict Step 174 regeneration."""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

N_WINDOWS = 12
N_STATIONS = 8
DT_S = 5
WINDOW_S = 7200
TRAINING_K = 8
BASE_WID = 1_793_130_000


def _station_coords():
    return {
        f"STA{i:02d}": (53.64 + (i - 3.5) * 1.4, 0.10 + (i - 3.5) * 2.2)
        for i in range(N_STATIONS)
    }


def _make_global_station_data(times: np.ndarray, coords: dict):
    out = {}
    seconds = times - times[0]
    latent = (
        1.8 * np.sin(2.0 * np.pi * seconds / 3900.0)
        + 0.7 * np.sin(2.0 * np.pi * seconds / 740.0)
    )
    for index, (station, (lat, lon)) in enumerate(coords.items()):
        scale = np.exp(
            -(abs(lat - 53.64) * 111.0 + abs(lon - 0.10) * 70.0)
            / 2600.0
        )
        rng = np.random.default_rng(5100 + index)
        noise = rng.normal(0.0, 0.12 + 0.025 * index, len(times))
        local = (
            scale * latent
            + 0.25 * np.sin(2.0 * np.pi * seconds / (1100.0 + 50 * index))
            + noise
        )
        out[station] = local
    truth = latent + 0.10 * np.sin(2.0 * np.pi * seconds / 1700.0)
    return out, truth


def _write_corpus(results_dir: Path) -> list[int]:
    coords = _station_coords()
    # Alternate one- and two-hour start intervals so both embargo arms and
    # genuinely future portions are exercised by the same synthetic corpus.
    starts = [BASE_WID]
    for i in range(1, N_WINDOWS):
        starts.append(starts[-1] + (3600 if i % 2 else 7200))

    global_start = starts[0] - WINDOW_S
    global_end = starts[-1] + WINDOW_S
    global_times = np.arange(global_start, global_end + DT_S, DT_S, dtype=float)
    station_data, truth = _make_global_station_data(global_times, coords)
    time_index = {int(t): i for i, t in enumerate(global_times)}

    for wid in starts:
        t_pre = np.arange(wid - WINDOW_S, wid + DT_S, DT_S, dtype=float)
        t_ho = np.arange(wid, wid + WINDOW_S, DT_S, dtype=float)
        pre_idx = np.asarray([time_index[int(t)] for t in t_pre])
        ho_idx = np.asarray([time_index[int(t)] for t in t_ho])

        available = global_times <= t_ho[-1]
        raw_series = {
            station: (global_times[available].copy(), values[available].copy())
            for station, values in station_data.items()
        }
        b_pre = truth[pre_idx].copy()
        b_ho = truth[ho_idx].copy()
        persist_level = float(b_pre[-1])
        persist_pred = np.full(len(t_ho), persist_level)
        stack_unc = (
            0.45 * np.sin(2.0 * np.pi * (t_ho - wid) / 2400.0)
            + 0.08 * np.cos(2.0 * np.pi * (t_ho - wid) / 520.0)
        )
        free_clk_ho = b_ho + 0.2 * np.sin(
            2.0 * np.pi * (t_ho - wid) / 900.0
        )
        window = {
            "t_pre": t_pre,
            "t_ho": t_ho,
            "b_pre": b_pre,
            "b_ho": b_ho,
            "persist_pred": persist_pred,
            "stack_unc": stack_unc,
            "free_clk_ho": free_clk_ho,
            "raw_series": raw_series,
            "station_coords": coords,
        }
        with (results_dir / f"raw_window_{wid}.pkl").open("wb") as f:
            pickle.dump(window, f, protocol=pickle.HIGHEST_PROTOCOL)
    return starts


def _production_cache_snapshot() -> dict[str, tuple[int, int]]:
    roots = (
        REPO_ROOT / "data" / "ppp_live" / "results" / "ridge_stats",
        REPO_ROOT / "data" / "ppp_live" / "results" / "ridge_stats_fit",
    )
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for root in roots
        if root.exists()
        for path in root.rglob("*")
        if path.is_file()
    }


def main() -> None:
    production_caches_before = _production_cache_snapshot()
    with tempfile.TemporaryDirectory(prefix="step174b-synthetic-") as tmp:
        root = Path(tmp)
        results_dir = root / "data" / "ppp_live" / "results"
        results_dir.mkdir(parents=True)
        starts = _write_corpus(results_dir)

        # Keep the synthetic basis compact while exercising station features
        # and all strict-causal cache/schema paths. These overrides are set
        # before the wrapper imports the production feature builder.
        os.environ.update(
            {
                "TEP_CAUSAL_RIDGE_STRICT_CAUSAL": "1",
                "TEP_CAUSAL_RIDGE_K": str(TRAINING_K),
                "TEP_CAUSAL_RIDGE_SMOOTH": "0",
                "TEP_CAUSAL_RIDGE_ECHO": "0",
                "TEP_CAUSAL_RIDGE_RATE": "0",
                "TEP_CAUSAL_RIDGE_CV": "0",
                "TEP_CAUSAL_RIDGE_FAST": "0",
                "TEP_CAUSAL_RIDGE_FAST2": "0",
                "TEP_CAUSAL_RIDGE_PREWIN": "0",
                "TEP_CAUSAL_RIDGE_FC": "0",
                "TEP_CAUSAL_RIDGE_WAVE": "0",
                "TEP_CAUSAL_RIDGE_SIDF": "0",
                "TEP_CAUSAL_RIDGE_CHAN": "0",
                "TEP_CAUSAL_RIDGE_CHAN_WL": "",
                "TEP_CAUSAL_RIDGE_BND": "0",
                "TEP_STEP174B_EXPECTED_SCHEMA": "nochan_strict",
                "TEP_STEP174_N_PERM": "5",
            }
        )

        from scripts.steps.step_174b_strict_causal_regenerate import main as regen

        out_path = root / "step_174b_output.json"
        result = regen(
            [
                "--results-dir",
                str(results_dir),
                "--out",
                str(out_path),
                "--corpus-end-wid",
                str(starts[-1]),
                "--corpus-n",
                str(N_WINDOWS),
                "--training-k",
                str(TRAINING_K),
            ]
        )
        assert result == 0
        assert out_path.exists(), "the output artifact was not written"
        artifact = json.loads(out_path.read_text())
        suite = artifact["engine_result"]
        clean = suite["purged_epoch_disjoint_horizons"]["clean_origin_fit_half"]

        assert artifact["strict_causal"] is True
        assert artifact["feature_schema"].endswith("_strict")
        assert artifact["corpus"]["window_ids"] == starts
        assert artifact["n_features"] >= N_STATIONS * 3
        assert artifact["n_stations"] == N_STATIONS
        assert suite["n_gram_windows_total"] == N_WINDOWS
        assert clean["n_fit_gram_members"] > 0
        assert clean["one_step_sealed_pure_correction"]["n"] > 0
        assert clean["strict_future_slice_pure"]["n"] > 0
        assert clean["embargo_3600s_1h_gap_pure"]["n"] > 0
        assert clean["embargo_7200s_2h_disjoint_pure"]["n"] > 0

        composite = clean["one_step_sealed_stack_composite"]["mean_pct"]
        pure = clean["one_step_sealed_pure_correction"]["mean_pct"]
        assert composite is not None and pure is not None
        assert not np.isclose(composite, pure), (
            "composite and pure correction were accidentally collapsed"
        )

        perm = suite["spatial_falsification_battery"][
            "station_identity_permutation_null"
        ]
        assert perm["n_permutations"] == 5

        cache_dir = results_dir / "ridge_stats"
        fit_cache_dir = results_dir / "ridge_stats_fit"
        assert len(list(cache_dir.glob("raw_window_*.npz"))) == N_WINDOWS
        assert len(list(fit_cache_dir.glob("raw_window_*.npz"))) == N_WINDOWS

        # The temporary tree is the only location that should receive corpus,
        # cache, or artifact writes; cleanup is handled by TemporaryDirectory.
        written = {p.resolve() for p in root.rglob("*") if p.is_file()}
        assert written
        assert all(root.resolve() in p.parents for p in written)
        assert _production_cache_snapshot() == production_caches_before, (
            "the synthetic run changed files in the production Gram caches"
        )

        print(
            "SYNTHETIC END-TO-END TEST PASSED: "
            f"{N_WINDOWS} windows, {artifact['n_features']} strict features, "
            f"{clean['one_step_sealed_pure_correction']['n']} clean-origin "
            "scores, and both embargo arms populated."
        )


if __name__ == "__main__":
    main()
