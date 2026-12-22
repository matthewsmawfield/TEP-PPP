#!/usr/bin/env python3
"""
STEP 45c -- Spatial-Scale Transfer Function through the Step 45 Two-Stage Controls.

Tests whether projecting out mean co-visibility Jbar and solar-time longitude
difference cos(Delta-lon) in the Step 45 two-stage temporal T4 regression
contracts a genuine multi-thousand-kilometre spatial correlation length
(e.g. lambda_true = 4,200 km) toward ~1,000 km purely through collinearity
between distance, Jbar, and cos(Delta-lon).

Method:
  Using available broadcast geometry and real SP3 visibility within the Step 45
  date range (2024100-2024106, 48 epochs/day, coverage recorded in output),
  we generate isotropic exponential spatial clock fields with covariance
  K_ij = exp(-d_ij / lambda_true) for lambda_true in {500, 1000, 2000, 4200,
  6000, 8000} km across 50 Monte Carlo realisations per scale, under two
  regimes:
    (A) Pure spatial field + independent station noise (SNR matched to
        broadcast short-baseline correlation ~0.55).
    (B) Spatial field + real-SP3 common-view satellite noise + solar-time
        longitude mode + independent station noise.
  Every draw is passed through the identical Step 45 stage-1 pooled-kappa
  estimator and stage-2 raw vs [Jbar, cos(Delta-lon)]-separated binned
  exponential distance fit.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.lib import tep_data as td  # noqa: E402
from scripts.steps import step_45_temporal_t4 as s45  # noqa: E402

OUT = PROJECT_ROOT / "results" / "outputs"
SCALES_KM = [500.0, 1000.0, 2000.0, 4200.0, 6000.0, 8000.0]
N_TRIALS = 50


def _chol_spd(K: np.ndarray) -> np.ndarray:
    """Symmetric positive-definite Cholesky with minimal jitter if needed."""
    K_sym = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K_sym)
    eigvals = np.maximum(eigvals, 1e-6)
    K_spd = (eigvecs * eigvals) @ eigvecs.T
    return np.linalg.cholesky(0.5 * (K_spd + K_spd.T))


def run_transfer_experiment(n_trials: int = N_TRIALS) -> dict:
    bdays = [f"2024{d:03d}" for d in range(100, 107)]
    epochs_s = np.linspace(0.0, 86400.0, s45.N_EPOCHS, endpoint=False)

    # Precompute available station geometry, distance matrices, and real SP3 visibility
    day_data = []
    for dt_tag, s in td.load_multi_day("broadcast", bdays):
        pc = s45._precompute_day(s, epochs_s, date_tag=dt_tag, systems=("G",))
        if pc is None:
            continue
        M_norm, J_pe, pairs_idx, nms_c, sts_c = pc
        geom = s45._pair_geom(sts_c, pairs_idx)
        rv = s45.load_real_visibility(dt_tag, sts_c, epochs_s, ("G",))
        if rv is None:
            continue
        n_sta = len(sts_c)
        D = np.zeros((n_sta, n_sta), dtype=float)
        lons = np.array([np.arctan2(st.ecef_m[1], st.ecef_m[0]) for st in sts_c])
        for i in range(n_sta):
            for j in range(i + 1, n_sta):
                d_ij = td.great_circle_km(sts_c[i], sts_c[j])
                D[i, j] = D[j, i] = d_ij
        day_data.append({
            "date_tag": dt_tag,
            "M_norm": M_norm,
            "D": D,
            "lons": lons,
            "vis": rv[0],
            "J_pe": J_pe,
            "pairs_idx": pairs_idx,
            "geom": geom,
        })

    if not day_data:
        raise RuntimeError("No valid broadcast days with SP3 visibility found")

    # Exact matched-support observed Step 45 benchmark on the identical 6-day / 25-26-station subset
    obs_tables = []
    for dd in day_data:
        obs_tables.extend(s45._pair_table(dd["M_norm"], dd["J_pe"], dd["pairs_idx"], dd["geom"]))
    obs_kap = s45._pooled_kappa(obs_tables)
    obs_a, obs_d, obs_jb, obs_dl = s45._alphas(obs_tables, obs_kap)
    obs_pc_j, _, obs_pc_dlon, obs_pc_ctrl, obs_fit_raw = s45._fit_distance(obs_a, obs_d, obs_jb, obs_dl)
    obs_a_sep = s45._resid_multi(obs_a, np.column_stack([obs_jb, np.cos(obs_dl)]))
    obs_fit_sep = s45._binned_distance_fit(obs_a_sep, obs_d)
    matched_obs = {
        "n_pair_days": len(obs_tables),
        "pooled_kappa": float(obs_kap),
        "raw_lambda_km": float(obs_fit_raw["lam"]),
        "raw_r2": float(obs_fit_raw["R2"]),
        "separated_lambda_km": float(obs_fit_sep["lam"]),
        "separated_r2": float(obs_fit_sep["R2"]),
        "pc_logd_given_jbar": float(obs_pc_j),
        "pc_logd_given_jbar_cosdlon": float(obs_pc_ctrl),
        "pc_cosdlon_given_jbar": float(obs_pc_dlon),
    }
    print(
        f"  [MATCHED OBSERVED SUBSET, n={len(obs_tables)}] raw={matched_obs['raw_lambda_km']:.0f} km "
        f"(R2={matched_obs['raw_r2']:.3f}) -> sep={matched_obs['separated_lambda_km']:.0f} km "
        f"(R2_sep={matched_obs['separated_r2']:.3f}, PC_j={matched_obs['pc_logd_given_jbar']:+.3f}, "
        f"PC_ctrl={matched_obs['pc_logd_given_jbar_cosdlon']:+.3f})"
    )

    rng = np.random.default_rng(20261222)
    results = {
        "step": "45c_spatial_scale_transfer",
        "timestamp": datetime.now().isoformat(),
        "n_days": len(day_data),
        "requested_days": bdays,
        "stations_by_day": {d["date_tag"]: len(d["D"]) for d in day_data},
        "seed": 20261222,
        "matched_observed_subset": matched_obs,
        "comparison_thresholds": {"raw_km": 4349, "separated_km": 1008,
                                  "separated_r2": 0.625, "partial_corr": -0.267},
        "n_trials_per_scale": n_trials,
        "scales_km": SCALES_KM,
        "regimes": {},
    }

    for regime in ("pure_spatial_plus_noise", "spatial_plus_covis_and_solar"):
        regime_rows = []
        for lam_true in SCALES_KM:
            # Precompute Cholesky factor for each day's station distance matrix
            chols = [_chol_spd(np.exp(-dd["D"] / lam_true)) for dd in day_data]
            raw_lams, sep_lams, raw_r2s, sep_r2s, pcs_j, pcs_ctrl = [], [], [], [], [], []
            comparisons = []
            for _ in range(n_trials):
                syn_tables = []
                for dd, L in zip(day_data, chols):
                    vis = dd["vis"]
                    n_ep, n_sta, n_sat = vis.shape
                    # Isotropic exponential spatial field: (n_ep, n_sta)
                    field = rng.standard_normal((n_ep, n_sta)) @ L.T
                    noise = 0.85 * rng.standard_normal((n_ep, n_sta))
                    if regime == "pure_spatial_plus_noise":
                        rx = field + noise
                    else:
                        sat_clk = rng.standard_normal((n_ep, n_sat))
                        W = vis.astype(float)
                        rx_cv = np.einsum("eik,ek->ei", W, sat_clk) / np.clip(W.sum(axis=2), 1e-9, None)
                        # Solar-time longitude mode (diurnal phase locked to local longitude)
                        phase = 2.0 * np.pi * epochs_s[:, None] / 86400.0 + dd["lons"][None, :]
                        rx_solar = 0.65 * np.cos(phase + rng.uniform(0, 2 * np.pi))
                        rx = field + 0.70 * rx_cv + rx_solar + noise
                    sd = rx.std(0)
                    sd[sd < 1e-9] = 1.0
                    M_syn = (rx - rx.mean(0)) / sd
                    syn_tables.extend(s45._pair_table(M_syn, dd["J_pe"], dd["pairs_idx"], dd["geom"]))

                kap = s45._pooled_kappa(syn_tables)
                a_s, d_s, jb_s, dl_s = s45._alphas(syn_tables, kap)
                pc_s, _, _, pc_ctrl_s, fit_raw = s45._fit_distance(a_s, d_s, jb_s, dl_s)
                a_sep = s45._resid_multi(a_s, np.column_stack([jb_s, np.cos(dl_s)]))
                fit_sep = s45._binned_distance_fit(a_sep, d_s)

                if np.isfinite([fit_raw["lam"], fit_sep["lam"], fit_sep["R2"], pc_ctrl_s]).all():
                    comparisons.append((fit_raw["lam"], fit_sep["lam"], fit_sep["R2"], pc_ctrl_s))
                if np.isfinite(fit_raw["lam"]):
                    raw_lams.append(float(fit_raw["lam"]))
                    raw_r2s.append(float(fit_raw["R2"]))
                if np.isfinite(fit_sep["lam"]):
                    sep_lams.append(float(fit_sep["lam"]))
                    sep_r2s.append(float(fit_sep["R2"]))
                if np.isfinite(pc_s):
                    pcs_j.append(float(pc_s))
                if np.isfinite(pc_ctrl_s):
                    pcs_ctrl.append(float(pc_ctrl_s))

            med_raw = float(np.median(raw_lams)) if raw_lams else None
            med_sep = float(np.median(sep_lams)) if sep_lams else None
            sep_arr = np.array(sep_lams) if sep_lams else np.array([])
            bnd_hit = float(np.mean((sep_arr <= 120.0) | (sep_arr >= 35000.0))) if len(sep_arr) else None
            row = {
                "lambda_true_km": lam_true,
                "raw_lambda_median_km": med_raw,
                "raw_lambda_p16_p84_km": [float(np.percentile(raw_lams, 16)), float(np.percentile(raw_lams, 84))] if raw_lams else None,
                "raw_lambda_iqr_km": [float(np.percentile(raw_lams, 25)), float(np.percentile(raw_lams, 75))] if raw_lams else None,
                "raw_r2_median": float(np.median(raw_r2s)) if raw_r2s else None,
                "separated_lambda_median_km": med_sep,
                "separated_lambda_p16_p84_km": [float(np.percentile(sep_lams, 16)), float(np.percentile(sep_lams, 84))] if sep_lams else None,
                "separated_lambda_iqr_km": [float(np.percentile(sep_lams, 25)), float(np.percentile(sep_lams, 75))] if sep_lams else None,
                "separated_boundary_hit_rate": bnd_hit,
                "separated_r2_median": float(np.median(sep_r2s)) if sep_r2s else None,
                "contraction_ratio_sep_over_true": float(med_sep / lam_true) if med_sep is not None else None,
                "contraction_ratio_sep_over_raw": float(med_sep / med_raw) if (med_sep is not None and med_raw) else None,
                "pc_logd_given_jbar_median": float(np.median(pcs_j)) if pcs_j else None,
                "pc_logd_given_jbar_cosdlon_median": float(np.median(pcs_ctrl)) if pcs_ctrl else None,
            }
            if comparisons:
                raw, sep, r2, pc = np.array(comparisons).T
                cut = results["comparison_thresholds"]
                row["comparison_counts"] = {
                    "finite": len(comparisons),
                    "contraction_at_least_observed": int(np.sum(
                        sep * cut["raw_km"] <= raw * cut["separated_km"])),
                    "upper_boundary": int(np.sum(sep >= 39999)),
                    "r2_at_least_observed": int(np.sum(r2 >= cut["separated_r2"])),
                    "pc_at_most_observed": int(np.sum(pc <= cut["partial_corr"])),
                }
            regime_rows.append(row)
            print(
                f"  [{regime}] true={lam_true:6.0f} km -> raw={med_raw:6.0f} km, "
                f"sep={med_sep:6.0f} km (bnd={bnd_hit*100:4.0f}%, R2_sep={row['separated_r2_median']:.3f}, "
                f"PC_ctrl={row['pc_logd_given_jbar_cosdlon_median']:+.3f})"
            )
        results["regimes"][regime] = regime_rows

    # Multi-band TEP kernel injection: lambda_LF=4,677 km, lambda_MF=1,502 km, lambda_HF=1,459 km
    multiband_specs = [
        ("multiband_equal_weight", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
        ("multiband_lf_dominant_60_25_15", (0.60, 0.25, 0.15)),
    ]
    results["multiband_tep_kernel"] = []
    for mb_name, (w_lf, w_mf, w_hf) in multiband_specs:
        chols_mb = [
            _chol_spd(
                w_lf * np.exp(-dd["D"] / 4677.0)
                + w_mf * np.exp(-dd["D"] / 1502.0)
                + w_hf * np.exp(-dd["D"] / 1459.0)
            )
            for dd in day_data
        ]
        raw_lams, sep_lams, raw_r2s, sep_r2s, pcs_j, pcs_ctrl = [], [], [], [], [], []
        for _ in range(n_trials):
            syn_tables = []
            for dd, L in zip(day_data, chols_mb):
                vis = dd["vis"]
                n_ep, n_sta, n_sat = vis.shape
                field = rng.standard_normal((n_ep, n_sta)) @ L.T
                sat_clk = rng.standard_normal((n_ep, n_sat))
                W = vis.astype(float)
                rx_cv = np.einsum("eik,ek->ei", W, sat_clk) / np.clip(W.sum(axis=2), 1e-9, None)
                phase = 2.0 * np.pi * epochs_s[:, None] / 86400.0 + dd["lons"][None, :]
                rx_solar = 0.65 * np.cos(phase + rng.uniform(0, 2 * np.pi))
                rx = field + 0.70 * rx_cv + rx_solar + 0.85 * rng.standard_normal((n_ep, n_sta))
                sd = rx.std(0); sd[sd < 1e-9] = 1.0
                M_syn = (rx - rx.mean(0)) / sd
                syn_tables.extend(s45._pair_table(M_syn, dd["J_pe"], dd["pairs_idx"], dd["geom"]))
            kap = s45._pooled_kappa(syn_tables)
            a_s, d_s, jb_s, dl_s = s45._alphas(syn_tables, kap)
            pc_s, _, _, pc_ctrl_s, fit_raw = s45._fit_distance(a_s, d_s, jb_s, dl_s)
            a_sep = s45._resid_multi(a_s, np.column_stack([jb_s, np.cos(dl_s)]))
            fit_sep = s45._binned_distance_fit(a_sep, d_s)
            if np.isfinite(fit_raw["lam"]):
                raw_lams.append(float(fit_raw["lam"])); raw_r2s.append(float(fit_raw["R2"]))
            if np.isfinite(fit_sep["lam"]):
                sep_lams.append(float(fit_sep["lam"])); sep_r2s.append(float(fit_sep["R2"]))
            if np.isfinite(pc_s):
                pcs_j.append(float(pc_s))
            if np.isfinite(pc_ctrl_s):
                pcs_ctrl.append(float(pc_ctrl_s))
        sep_arr = np.array(sep_lams)
        mb_row = {
            "name": mb_name,
            "weights_LF_MF_HF": [w_lf, w_mf, w_hf],
            "scales_LF_MF_HF_km": [4677.0, 1502.0, 1459.0],
            "raw_lambda_median_km": float(np.median(raw_lams)),
            "raw_lambda_p16_p84_km": [float(np.percentile(raw_lams, 16)), float(np.percentile(raw_lams, 84))],
            "raw_r2_median": float(np.median(raw_r2s)),
            "separated_lambda_median_km": float(np.median(sep_lams)),
            "separated_lambda_p16_p84_km": [float(np.percentile(sep_lams, 16)), float(np.percentile(sep_lams, 84))],
            "separated_boundary_hit_rate": float(np.mean((sep_arr <= 120.0) | (sep_arr >= 35000.0))),
            "separated_r2_median": float(np.median(sep_r2s)),
            "pc_logd_given_jbar_median": float(np.median(pcs_j)),
            "pc_logd_given_jbar_cosdlon_median": float(np.median(pcs_ctrl)),
        }
        results["multiband_tep_kernel"].append(mb_row)
        print(
            f"  [{mb_name}] raw={mb_row['raw_lambda_median_km']:6.0f} km (R2={mb_row['raw_r2_median']:.3f}) -> "
            f"sep={mb_row['separated_lambda_median_km']:6.0f} km (p16-84={[round(x) for x in mb_row['separated_lambda_p16_p84_km']]}, "
            f"R2_sep={mb_row['separated_r2_median']:.3f}, PC_ctrl={mb_row['pc_logd_given_jbar_cosdlon_median']:+.3f})"
        )

    out_path = OUT / "step_45c_spatial_scale_transfer.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")
    return results


if __name__ == "__main__":
    run_transfer_experiment()
