#!/usr/bin/env python3
"""STEP 181e: Matched-domain (matched fractional-frequency & matched integrated-phase)
target-blind 43-mode optical-to-GNSS global localisation audit.

Freezes the complete 3-pair x 4-cell matched-domain localisation matrix into
results/outputs/step_181e_matched_domain_optical_localisation.json so every
matched-domain localisation figure in B33 traces 1-to-1 to a committed,
checksummed pipeline output.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "steps"))
import step_181_european_optical_fiber_2023 as s181

OUT = REPO / "results" / "outputs" / "step_181e_matched_domain_optical_localisation.json"


def _load_opt_300s(name: str) -> dict[int, np.ndarray]:
    files_data = s181._load_pair_files_valid(name)
    t = np.concatenate([tf for _, tf, _ in files_data])
    y = np.concatenate([yf for _, _, yf in files_data])
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    ok = np.abs(y - med) <= 6.0 * mad
    t, y = t[ok], y[ok]
    mjd_int = np.floor(t).astype(int)
    b288 = np.clip(np.floor((t - mjd_int) * 288.0).astype(int), 0, 287)
    key = mjd_int * 288 + b288
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    valid = cnt >= 30
    u, means = u[valid], np.bincount(inv, weights=y)[valid] / cnt[valid]
    by_mjd: dict[int, np.ndarray] = {}
    for k, val in zip(u, means):
        d0, slot = int(k // 288), int(k % 288)
        if d0 not in by_mjd:
            by_mjd[d0] = np.full(288, np.nan)
        by_mjd[d0][slot] = val
    return by_mjd


def main() -> None:
    t0 = time.perf_counter()
    if not s181.GNSS_DIR.exists():
        raise FileNotFoundError(f"Contemporaneous GNSS archive missing: {s181.GNSS_DIR}")

    opt_pairs = {
        "PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten": (_load_opt_300s("PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten"), "PTB"),
        "PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten": (_load_opt_300s("PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten"), "PTB"),
        "NPL_YbE3-NPL_Sr1": (_load_opt_300s("NPL_YbE3-NPL_Sr1"), "NPL"),
    }
    all_mjds = sorted(set.union(*(set(d) for d, _ in opt_pairs.values())))
    doys = sorted([d0 - 59944 for d0 in all_mjds])

    fs75 = sorted(glob.glob(os.path.join(s181.GNSS_DIR, "*_2023075.npz")))
    st_coords = {}
    for f in fs75:
        d = np.load(f)
        st = str(d["station"])
        x, y, z = float(d["approx_x"]), float(d["approx_y"]), float(d["approx_z"])
        r = np.sqrt(x * x + y * y + z * z)
        st_coords[st] = (float(np.degrees(np.arcsin(z / r))), float(np.degrees(np.arctan2(y, x))))

    freqs = np.fft.rfftfreq(288, d=300.0)
    band = (freqs >= 10e-6) & (freqs <= 500e-6)
    f_band = freqs[band]
    t_sec = np.arange(288, dtype=float) * 300.0
    cos_B = np.cos(2.0 * np.pi * np.outer(t_sec, f_band))
    sin_B = np.sin(2.0 * np.pi * np.outer(t_sec, f_band))

    gnss_data: dict[str, dict[str, dict[int, np.ndarray]]] = {
        "ionofree_clock_bias_ns": {},
        "precise_clock_bias_ns": {},
    }
    for doy in doys:
        mjd = 59944 + doy
        for f in glob.glob(os.path.join(s181.GNSS_DIR, f"*_2023{doy:03d}.npz")):
            st = os.path.basename(f).split("_")[0]
            if st not in st_coords:
                continue
            d = np.load(f)
            ts = d["timestamps"].astype(float)
            slots = np.clip(np.round(ts / 300.0).astype(int), 0, 287)
            for field in gnss_data:
                if field not in d.files:
                    continue
                arr = d[field].astype(float)
                if len(arr) == 288:
                    grid = arr
                elif len(arr) == len(slots):
                    grid = np.full(288, np.nan)
                    grid[slots] = arr
                else:
                    continue
                if np.isfinite(grid).sum() >= 200:
                    gnss_data[field].setdefault(st, {})[mjd] = grid

    t_idx = np.arange(288, dtype=float)

    def _run_cell(opt_d: dict[int, np.ndarray], lab0: str, field: str, domain: str) -> dict:
        true_lat, true_lon = s181.COORDS[lab0]
        sts, mode_rows, lats, lons = [], [], [], []
        for st, st_days in sorted(gnss_data[field].items()):
            common = [mjd for mjd in opt_d if mjd in st_days]
            if len(common) < 8:
                continue
            day_modes = []
            for mjd in common:
                xo = opt_d[mjd]
                xg = st_days[mjd]
                if domain == "matched_frequency":
                    xg_use = np.full(288, np.nan)
                    xg_use[1:] = np.diff(xg) / 300.0
                    v = np.isfinite(xo) & np.isfinite(xg_use)
                    if v.sum() < 48:
                        continue
                    xoc = np.where(v, xo - np.mean(xo[v]), 0.0)
                    xgc = np.where(v, xg_use - np.mean(xg_use[v]), 0.0)
                elif domain == "matched_phase":
                    # Accumulate phase over the identical active support v for both optical and GNSS
                    # (preventing asymmetric cross-gap GNSS drift across mid-day optical unlock gaps)
                    # and project onto the 43 in-band Fourier modes strictly on v (eliminating 0.0 gap-edge step cliffs).
                    yg_inc = np.full(288, np.nan)
                    yg_inc[1:] = np.diff(xg) / 300.0
                    v = np.isfinite(xo) & np.isfinite(yg_inc)
                    if v.sum() < 48:
                        continue
                    yo_c = np.where(v, xo - np.mean(xo[v]), 0.0)
                    yg_c = np.where(v, yg_inc - np.mean(yg_inc[v]), 0.0)
                    phi_opt = np.cumsum(yo_c) * 300.0
                    phi_gnss = np.cumsum(yg_c) * 300.0
                    X_lin = np.column_stack([np.ones(v.sum()), t_idx[v]])
                    po_v = phi_opt[v] - X_lin @ np.linalg.lstsq(X_lin, phi_opt[v], rcond=None)[0]
                    pg_v = phi_gnss[v] - X_lin @ np.linalg.lstsq(X_lin, phi_gnss[v], rcond=None)[0]
                    basis_v = cos_B[v] - 1j * sin_B[v]
                    Fo = po_v @ basis_v
                    Fg = pg_v @ basis_v
                else:
                    raise ValueError(domain)
                if domain != "matched_phase":
                    Fo = np.fft.rfft(xoc)[band]
                    Fg = np.fft.rfft(xgc)[band]
                day_modes.append(np.cos(np.angle(Fo * np.conj(Fg))))
            if len(day_modes) >= 8:
                sts.append(st)
                lats.append(st_coords[st][0])
                lons.append(st_coords[st][1])
                mode_rows.append(np.mean(day_modes, axis=0))
        M = np.asarray(mode_rows)
        lats_a, lons_a = np.asarray(lats), np.asarray(lons)
        nmodes = M.shape[1]
        rng = np.random.default_rng(79001)
        r_all = s181.locate(s181.mode_signature(M, np.ones(nmodes, bool)), lats_a, lons_a, true_lat, true_lon, "exponential", rng)
        r_even = s181.locate(s181.mode_signature(M, np.arange(nmodes) % 2 == 0), lats_a, lons_a, true_lat, true_lon, "exponential", rng)
        r_odd = s181.locate(s181.mode_signature(M, np.arange(nmodes) % 2 == 1), lats_a, lons_a, true_lat, true_lon, "exponential", rng)
        return {
            "n_reference_stations": int(len(sts)),
            "surface_error_km": round(float(r_all["surface_error_km"]), 1),
            "p_err": round(float(r_all["geometry_null"]["p_localisation_error_le_observed"]), 4),
            "p_score": round(float(r_all["geometry_null"]["p_best_score_ge_observed"]), 4),
            "even_modes_error_km": round(float(r_even["surface_error_km"]), 1),
            "odd_modes_error_km": round(float(r_odd["surface_error_km"]), 1),
            "geometry_null_median_error_km": round(float(r_all["geometry_null"]["median_localisation_error_km"]), 1),
        }

    pairs_out = {}
    for pname, (opt_d, lab0) in opt_pairs.items():
        pairs_out[pname] = {
            "laboratory": lab0,
            "n_optical_days": int(len(opt_d)),
            "matched_frequency_ionofree": _run_cell(opt_d, lab0, "ionofree_clock_bias_ns", "matched_frequency"),
            "matched_frequency_precise": _run_cell(opt_d, lab0, "precise_clock_bias_ns", "matched_frequency"),
            "matched_phase_ionofree": _run_cell(opt_d, lab0, "ionofree_clock_bias_ns", "matched_phase"),
            "matched_phase_precise": _run_cell(opt_d, lab0, "precise_clock_bias_ns", "matched_phase"),
        }

    out = {
        "step": "181e",
        "title": "Matched-domain (matched fractional-frequency and matched integrated-phase) 43-mode optical-to-GNSS global localisation",
        "runtime_environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "frequency_band_uHz": [10.0, 500.0],
        "n_modes": int(np.sum(band)),
        "kernel_lambda_km": 4201.0,
        "pairs": pairs_out,
        "runtime_seconds": round(float(time.perf_counter() - t0), 2),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
