#!/usr/bin/env python3
"""End-to-end validation of Step 182 prospective forward scoring."""

from __future__ import annotations

import json
import pytest
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.steps.step_182_prospective_forward_score import run_prospective_score

N_WINDOWS = 12
N_STATIONS = 6
DT_S = 10
WINDOW_S = 7200
TRAINING_K = 6
BASE_WID = 1_793_130_000


def _station_coords():
    return {
        f"STA{i:02d}": (53.64 + (i - 2.5) * 1.5, 0.10 + (i - 2.5) * 2.0)
        for i in range(N_STATIONS)
    }


def _write_corpus(results_dir: Path) -> tuple[list[int], str]:
    coords = _station_coords()
    starts = [BASE_WID + i * 3600 for i in range(N_WINDOWS)]
    global_start = starts[0] - WINDOW_S
    global_end = starts[-1] + WINDOW_S
    global_times = np.arange(global_start, global_end + DT_S, DT_S, dtype=float)

    seconds = global_times.copy() - global_times[0]
    latent = 1.5 * np.sin(2.0 * np.pi * seconds / 3600.0)
    station_data = {}
    for index, (station, (lat, lon)) in enumerate(coords.items()):
        scale = np.exp(-(abs(lat - 53.64) * 111.0 + abs(lon - 0.10) * 70.0) / 2500.0)
        rng = np.random.default_rng(6000 + index)
        noise = rng.normal(0.0, 0.1, len(global_times))
        station_data[station] = scale * latent + noise
    truth = latent + 0.05 * np.sin(2.0 * np.pi * seconds / 1200.0)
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
        persist_pred = np.full(len(t_ho), float(b_pre[-1]))
        stack_unc = 0.3 * np.sin(2.0 * np.pi * (t_ho - wid) / 2000.0)
        window = {
            "t_pre": t_pre,
            "t_ho": t_ho,
            "b_pre": b_pre,
            "b_ho": b_ho,
            "persist_pred": persist_pred,
            "stack_unc": stack_unc,
            "raw_series": raw_series,
            "station_coords": coords,
        }
        with (results_dir / f"raw_window_{wid}.pkl").open("wb") as f:
            pickle.dump(window, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Commitment instant set exactly at the end of the K-th window (starts[TRAINING_K - 1] + WINDOW_S)
    commit_epoch = starts[TRAINING_K - 1] + WINDOW_S
    import datetime as dt
    commit_utc = dt.datetime.fromtimestamp(commit_epoch, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return starts, commit_utc


def test_step_182_prospective(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="step182-synthetic-") as tmp:
        root = Path(tmp)
        results_dir = root / "data" / "ppp_live" / "results"
        results_dir.mkdir(parents=True)
        starts, commit_utc = _write_corpus(results_dir)

        settings = {
            "TEP_RIDGE_FIT_MIN_EPOCHS": "600",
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
            "TEP_STEP182_MIN_FUTURE_EPOCHS": "100",
        }
        for key, value in settings.items():
            monkeypatch.setenv(key, value)

        out_path = root / "step_182_output.json"
        res = run_prospective_score(
            results_dir=results_dir,
            out_path=out_path,
            commitment_utc=commit_utc,
            training_k=TRAINING_K,
            max_lead_steps=12,
        )

        assert out_path.exists()
        artifact = json.loads(out_path.read_text())
        assert artifact["step"] == "step_182_prospective_forward_score"
        assert artifact["feature_mode"] == "strict-causal"
        assert len(artifact["records"]) > 0
        assert artifact["corpus"]["n_postcommitment_windows"] == N_WINDOWS - TRAINING_K
        one_step = artifact["primary_metrics"]["one_step_pure_vs_persistence"]
        assert one_step["n"] == N_WINDOWS - TRAINING_K
        assert "lead_ladder_pure" in artifact["primary_metrics"]
        assert "falsification_rule_evaluation" in artifact
        assert artifact["falsification_rule_evaluation"]["status"] == "pending_insufficient_epoch_disjoint_windows"

        assert artifact["corpus"]["n_fit_gram_members"] == N_WINDOWS - 1
        assert artifact["commitment"]["commitment_sha256"] is None
        assert artifact["commitment"]["mode"] == "custom_replay"
        assert one_step["mean_pct"] != 0
        first = artifact["records"][0]
        assert first["strict_future_n_epochs"] == 359
        assert first["first_future_epoch"] > first["cutoff_epoch"]
        assert all(r["first_future_epoch"] > r["cutoff_epoch"] for r in res["records"])

        # Same paths, higher minimum. Cached training must not hide the failure.
        monkeypatch.setenv("TEP_RIDGE_FIT_MIN_EPOCHS", "1200")
        with pytest.raises(RuntimeError, match="Missing fit Gram"):
            run_prospective_score(results_dir, root / "invalid.json", commit_utc, TRAINING_K)
        assert not (root / "invalid.json").exists()


def test_corrections_are_prefix_invariant():
    from scripts.steps.step_182_prospective_forward_score import _corrections
    raw = np.linspace(-4, 4, 30)
    args = (np.ones(30), np.linspace(0, 1, 30), 0.8, 8)
    before = _corrections(raw, *args)
    raw[15:] += 1e5
    for x, y in zip(before, _corrections(raw, *args)):
        np.testing.assert_array_equal(x[:15], y[:15])
