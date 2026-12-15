"""Strict per-epoch causality invariance tests for the TEP-PPP rolling-ridge
feature bank (rpi/gps_web.py::_ridge_feature_dict).

A feature vector F(h) is strictly causal if and only if perturbing ANY input
time series strictly after epoch h0 leaves F(h) unchanged for all h <= h0.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rpi"))
import gps_web  # noqa: E402


def _make_synthetic_window(seed: int = 20261209, n: int = 720, dt: float = 10.0):
    """Build a realistic window dict exercising every feature block."""
    rng = np.random.default_rng(seed)
    h = np.arange(n, dtype=float) * dt  # 0 .. 7190 s
    t_pre = np.arange(-7200.0, 1.0, dt)
    t0 = float(t_pre[-1])

    def _series(scale=1.0):
        return np.cumsum(rng.normal(0.0, scale, size=n)) / np.sqrt(n)

    b_pre = np.cumsum(rng.normal(0.0, 0.05, size=len(t_pre)))
    persist_pred = np.full(n, float(b_pre[-1]))
    free_clk_ho = persist_pred + _series(0.8)

    # 10 synthetic stations on absolute timestamps covering pre + holdout
    t_sta = np.arange(-7200.0, h[-1] + dt, dt)
    raw_series = {}
    station_coords = {}
    for i in range(10):
        sta = f"STA{i:02d}"
        vals = np.cumsum(rng.normal(0.0, 0.2, size=len(t_sta)))
        raw_series[sta] = (t_sta.copy(), vals)
        station_coords[sta] = (51.0 + 0.6 * i, -2.0 + 0.8 * i)

    corr_d = {
        "t_pre": t_pre,
        "b_pre": b_pre,
        "persist_pred": persist_pred,
        "free_clk_ho": free_clk_ho,
        "raw_corr": _series(0.5),
        "self_corr": _series(0.5),
        "self_sid_corr": _series(0.5),
        "chanA_corr": _series(0.5),
        "raw_series": raw_series,
        "station_coords": station_coords,
    }
    return h, t0, corr_d


def _perturb_future(h, t0, corr_d, h_cut: float = 3600.0, amplitude: float = 1e4):
    """Add large perturbations strictly AFTER h_cut (h > h_cut)."""
    rng = np.random.default_rng(9999)
    out = dict(corr_d)
    fut = h > h_cut
    assert fut.any() and (~fut).any()

    for key in ("raw_corr", "self_corr", "self_sid_corr", "chanA_corr", "free_clk_ho"):
        arr = np.array(corr_d[key], dtype=float, copy=True)
        arr[fut] += amplitude * (1.0 + rng.normal(0.0, 0.2, size=int(fut.sum())))
        out[key] = arr

    rs_new = {}
    for sta, (st, sv) in corr_d["raw_series"].items():
        st_c = np.array(st, dtype=float, copy=True)
        sv_c = np.array(sv, dtype=float, copy=True)
        sfut = st_c > (t0 + h_cut)
        sv_c[sfut] += amplitude * (1.0 + rng.normal(0.0, 0.2, size=int(sfut.sum())))
        rs_new[sta] = (st_c, sv_c)
    out["raw_series"] = rs_new
    return out


def _enable_all_feature_flags(monkeypatch):
    for var in (
        "TEP_CAUSAL_RIDGE_CHAN",
        "TEP_CAUSAL_RIDGE_SMOOTH",
        "TEP_CAUSAL_RIDGE_ECHO",
        "TEP_CAUSAL_RIDGE_RATE",
        "TEP_CAUSAL_RIDGE_CV",
        "TEP_CAUSAL_RIDGE_FAST",
        "TEP_CAUSAL_RIDGE_FAST2",
        "TEP_CAUSAL_RIDGE_PREWIN",
        "TEP_CAUSAL_RIDGE_BND",
        "TEP_CAUSAL_RIDGE_FC",
        "TEP_CAUSAL_RIDGE_FCB",
        "TEP_CAUSAL_RIDGE_WAVE",
    ):
        monkeypatch.setenv(var, "1")
    monkeypatch.setenv("TEP_CAUSAL_RIDGE_FCV", "gate")
    monkeypatch.setenv("TEP_CAUSAL_RIDGE_SIDF", "0")


def test_default_ridge_mode_is_strictly_causal(monkeypatch):
    """Default mode (no env override) must be strictly trailing-only causal."""
    monkeypatch.delenv("TEP_CAUSAL_RIDGE_STRICT_CAUSAL", raising=False)
    assert gps_web._ridge_strict_causal_enabled() is True


def test_strict_causal_feature_bank_invariant_to_future_perturbations(monkeypatch):
    """Every feature column at h <= h_cut must be invariant under arbitrary
    perturbations strictly at h > h_cut."""
    _enable_all_feature_flags(monkeypatch)
    monkeypatch.delenv("TEP_CAUSAL_RIDGE_STRICT_CAUSAL", raising=False)

    h, t0, base = _make_synthetic_window()
    h_cut = 3600.0
    pert = _perturb_future(h, t0, base, h_cut=h_cut, amplitude=1e4)

    f_base = gps_web._ridge_feature_dict(h, base)
    f_pert = gps_web._ridge_feature_dict(h, pert)

    assert len(f_base) > 100
    assert set(f_base.keys()) == set(f_pert.keys())

    # No negative-lag or symmetric forward-tap keys allowed in strict causal mode
    for k in f_base:
        assert "@-" not in k, f"Negative (future) lag key present in strict mode: {k}"
        assert not k.startswith("sidE") and not k.startswith("sidO"), (
            f"Symmetric future-peeking sidereal tap present in strict mode: {k}"
        )

    past_mask = h <= h_cut
    leaks = []
    for k in sorted(f_base):
        diff = float(np.max(np.abs(f_pert[k][past_mask] - f_base[k][past_mask])))
        if diff > 1e-10:
            leaks.append((k, diff))
    assert not leaks, f"Future perturbation leaked into h <= {h_cut}: {leaks[:10]}"


def test_legacy_batch_mode_explicitly_detects_lookahead(monkeypatch):
    """Sanity check: legacy symmetric batch mode (strict_causal=False) must
    trigger future leakage so the invariance test is provably sensitive."""
    _enable_all_feature_flags(monkeypatch)
    h, t0, base = _make_synthetic_window()
    h_cut = 3600.0
    pert = _perturb_future(h, t0, base, h_cut=h_cut, amplitude=1e4)

    f_base = gps_web._ridge_feature_dict(h, base, strict_causal=False)
    f_pert = gps_web._ridge_feature_dict(h, pert, strict_causal=False)
    past_mask = h <= h_cut

    n_leaking = sum(
        1 for k in f_base
        if k in f_pert and float(np.max(np.abs(f_pert[k][past_mask] - f_base[k][past_mask]))) > 1e-6
    )
    assert n_leaking > 50, "Expected legacy batch mode to show look-ahead on future perturbation"
