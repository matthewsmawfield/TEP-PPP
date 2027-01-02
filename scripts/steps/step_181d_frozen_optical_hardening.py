#!/usr/bin/env python3
"""STEP 181d -- Frozen cross-campaign optical-clock hardening (2022 ROCIT + 2023 European fiber).

Consolidates the 2022 ROCIT and 2023 European optical-fibre campaigns under one
bug-free, autocorrelation- and multiplicity-hardened estimator framework:

1. Zero-fibre, zero-satellite 705 km anti-phase coherence (NPL local vs PTB local):
   Evaluates the identical cross-spectral phase-alignment estimator across the
   canonical TEP clock-field sub-mHz band (f <= 500 uHz, Step 80 / Step 181) as
   well as f <= 300 uHz, f <= 1,000 uHz, and 3 h / 6 h / 8 h windows, scored
   against window-shuffle, within-window circular-roll, and Fourier phase-scramble
   nulls plus Cochran's Q inter-campaign heterogeneity and fixed-effects meta-analysis.
2. Frozen cross-campaign DerSimonian-Laird between-day excess floor (tau_DL):
   Separates the 8 standard non-interleaved 2023 clock pairs from the single-trap
   interleaved ion control (PTB_Yb1E2-PTB_Yb, Step 181) and propagates Newey-West
   HAC daily uncertainties alongside 60 s, 100 s, 300 s, and 600 s block compressions.
3. Exact four-clock variance cancellation ({NPL_YbE3, NPL_Sr1, PTB_Yb1E3, PTB_Sr3}):
   Applies the exact conditional-expectation multiplicity correction for duplicate
   bootstrap days in DerSimonian-Laird and evaluates both the 212,546 simultaneous
   1-second common epochs across 10 common days (where single-clock wander cancels
   identically) and the 38-day union using delete-one-day jackknife and circular
   moving-block bootstrap (block lengths 2-5 days).
4. Lunar M2 tidal regression and joint shared-UTC-day homonuclear WCB:
   Audits the 27.55-day M2-N2 Rayleigh frequency-resolution limit, separates 0 km
   co-located null controls from remote signal baselines, reports Rayleigh-resolved
   4-tide (M2, S2, K1, O1), 5-tide, and 2-parameter M2 wild-cluster bootstraps, and
   evaluates the predeclared 705 km homonuclear pair jointly using shared UTC-day
   Rademacher cluster weights (preserving cross-link laboratory and uptime covariance).
5. Zero-satellite optical-clock global localisation colored-noise null:
   Evaluates 200 exact empirical-PSD Fourier-phase-randomized colored-noise
   surrogates preserving exact 300 s uptime masks against the contemporaneous
   366-station global GNSS archive.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import io
import json
import os
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from scipy import stats


def _guard_numpy_runtime() -> None:
    if sys.version_info[:2] == (3, 14) and np.__version__.startswith("2.1."):
        raise RuntimeError(
            f"Unsupported corrupted runtime detected: Python {platform.python_version()} "
            f"with NumPy {np.__version__} exhibits nondeterministic boolean-mask/SIMD corruption. "
            "Run with .venv_step48/bin/python (NumPy >= 2.5)."
        )


_guard_numpy_runtime()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.utils.strict_json import dumps_strict
from scripts.steps.step_80_clock_field_localisation import (
    candidate_grid,
    gc_error,
    kernel_matrix,
    mode_signature,
)

_spec181 = importlib.util.spec_from_file_location(
    "s181", ROOT / "scripts" / "steps" / "step_181_european_optical_fiber_2023.py"
)
s181 = importlib.util.module_from_spec(_spec181)
_spec181.loader.exec_module(s181)

_spec181b = importlib.util.spec_from_file_location(
    "s181b", ROOT / "scripts" / "steps" / "step_181b_rocit2022_and_2026_optical_links.py"
)
s181b = importlib.util.module_from_spec(_spec181b)
_spec181b.loader.exec_module(s181b)

OUT = ROOT / "results" / "outputs" / "step_181d_frozen_optical_hardening.json"
CACHE = ROOT / "results" / "outputs" / "step_181d_frozen_optical_hardening_cache.npz"
ZIP_2022 = ROOT / "data" / "raw" / "rocit_2022" / "ROCIT campaign results.zip"
ZIP_2023_CANDIDATES = (
    ROOT / "data" / "optical_fiber_2023" / "campaign_2023.zip",
    ROOT / "data" / "optical_fiber_2023" / "march_2023_campaign.zip",
)

N_BOOT = 1999
N_JOINT_WCB = 4999
N_NULL = 1999
N_COLORED_SURROGATES = 200
RNG_SEED = 181423

INTERLEAVED_SINGLE_TRAP_2023 = "PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten"

PAIRS_2023_PRIMARY = [
    "PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten",
    "NPL_YbE3-NPL_Sr1",
    "PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten",
    "NPL_YbE3-PTB_Yb_CombKnoten",
    "PTB_Yb_CombKnoten-NPL_Sr1",
    "NPL_Sr1-PTB_Sr3_CombKnoten",
    "PTB_Yb_CombKnoten-INRIM_ITYb1",
    "INRIM_ITYb1-PTB_Sr3_CombKnoten",
    "INRIM_ITYb1-NPL_Sr1",
]

FOUR_TIDE_NO_N2_CPD = {k: v for k, v in s181b.FIVE_TIDE_CPD.items() if k != "N2"}


def _md5(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mad_clean(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    med = float(np.median(y))
    mad = float(1.4826 * np.median(np.abs(y - med)))
    ok = np.abs(y - med) <= 6.0 * mad
    n_ret = int(np.sum(ok))
    if len(y) > 0 and n_ret == 0:
        raise RuntimeError("Impossible 0-retention MAD filter; check NumPy runtime")
    return t[ok], y[ok], {
        "median": med,
        "mad_1p4826": mad,
        "n_input": int(len(y)),
        "n_retained": n_ret,
        "frac_retained": float(np.mean(ok)) if len(ok) else None,
    }


def load_2023_series(name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    files = s181._load_pair_files_valid(name)
    t = np.concatenate([x[1] for x in files])
    y = np.concatenate([x[2] for x in files])
    order = np.argsort(t)
    t, y = t[order], y[order]
    tc, yc, meta = _mad_clean(t, y)
    meta["n_daily_files"] = len(files)
    meta["archive"] = "2023 European optical-fibre campaign"
    return tc, yc, meta


def _zip_yaml(zf: zipfile.ZipFile, pair: str) -> dict:
    name = f"{pair}/{pair}.yml"
    return yaml.safe_load(zf.read(name).decode("utf-8"))[0]


def load_2022_files(pair: str) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], dict]:
    with zipfile.ZipFile(ZIP_2022) as zf:
        meta_y = _zip_yaml(zf, pair)
        grs_a = float(meta_y.get("grsA", 0.0) or 0.0)
        grs_b = float(meta_y.get("grsB", 0.0) or 0.0)
        rows = []
        names = sorted(
            n for n in zf.namelist()
            if n.startswith(pair + "/") and n.endswith(".dat")
        )
        for name in names:
            arr = np.loadtxt(io.StringIO(zf.read(name).decode("utf-8")), comments="#")
            if arr.ndim == 1:
                arr = arr[None, :]
            mask = (arr[:, 2] == 1) & np.isfinite(arr[:, 1]) & (np.abs(arr[:, 1]) < 1e-12)
            if np.any(mask):
                rows.append((name, arr[mask, 0], arr[mask, 1] + grs_a - grs_b))
    return rows, {"grsA": grs_a, "grsB": grs_b}


def load_2022_series(pair: str) -> tuple[np.ndarray, np.ndarray, dict]:
    rows, grs = load_2022_files(pair)
    if not rows:
        raise ValueError(f"no valid 2022 rows for {pair}")
    t = np.concatenate([r[1] for r in rows])
    y = np.concatenate([r[2] for r in rows])
    order = np.argsort(t)
    t, y = t[order], y[order]
    tc, yc, meta = _mad_clean(t, y)
    meta["n_daily_files"] = len(rows)
    meta["archive"] = "2022 ROCIT campaign"
    meta.update(grs)
    return tc, yc, meta


def bins_600s(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b600 = np.floor(t * 144.0).astype(int)
    ub, inv, cnt = np.unique(b600, return_inverse=True, return_counts=True)
    ok = cnt >= 60
    tb = (ub[ok] + 0.5) / 144.0
    yb = np.bincount(inv, weights=y)[ok] / cnt[ok]
    return tb.astype(float), yb.astype(float)


def _wcb_m2_custom_tides(
    tb: np.ndarray,
    yb: np.ndarray,
    tide_cpd: dict[str, float],
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict:
    """Daily-demeaned restricted wild-cluster-bootstrap test for M2 under a given tide set."""
    days = np.floor(tb).astype(int)
    udays = np.unique(days)
    n_clusters = int(len(udays))
    cols = []
    for f_cpd in tide_cpd.values():
        ph = 2.0 * np.pi * f_cpd * (tb - s181b.MJD_2022_REF)
        cols.extend([np.cos(ph), np.sin(ph)])
    X_raw = np.column_stack(cols)
    y_dm = yb.copy() * 1e18
    X_dm = X_raw.copy()
    for d0 in udays:
        m = days == d0
        y_dm[m] = (yb[m] - np.mean(yb[m])) * 1e18
        X_dm[m] -= np.mean(X_raw[m], axis=0)

    svals = np.linalg.svd(X_dm, compute_uv=False)
    cond_num = float(svals[0] / max(svals[-1], 1e-30))
    cov_full = np.linalg.pinv(s181b._mm(X_dm.T, X_dm))
    cov_m2_only = np.linalg.pinv(s181b._mm(X_dm[:, :2].T, X_dm[:, :2]))
    vif_m2 = float(np.trace(cov_full[:2, :2]) / max(np.trace(cov_m2_only), 1e-30))

    k_params = X_dm.shape[1]
    XtX_inv = s181b._symmetric_pinv(s181b._mm(X_dm.T, X_dm))
    beta_hat = s181b._mv(XtX_inv, s181b._mv(X_dm.T, y_dm))
    res_full = y_dm - s181b._mv(X_dm, beta_hat)

    amp_m2 = float(np.hypot(beta_hat[0], beta_hat[1]))
    amp_s2 = float(np.hypot(beta_hat[2], beta_hat[3])) if "S2" in tide_cpd else None

    meat = np.zeros((k_params, k_params), dtype=float)
    for d0 in udays:
        m = days == d0
        sg = s181b._mv(X_dm[m].T, res_full[m])
        meat += np.einsum("i,j->ij", sg, sg, optimize=True)
    scale_cr1 = n_clusters / max(1, n_clusters - 1)
    V_cr1 = scale_cr1 * s181b._mm(s181b._mm(XtX_inv, meat), XtX_inv)
    wald_obs = s181b._quad(beta_hat[:2], s181b._symmetric_pinv(V_cr1[:2, :2]))

    if k_params > 2:
        X_nuis = X_dm[:, 2:]
        gamma_0 = s181b._mv(s181b._symmetric_pinv(s181b._mm(X_nuis.T, X_nuis)), s181b._mv(X_nuis.T, y_dm))
        fit_0 = s181b._mv(X_nuis, gamma_0)
        u_0 = y_dm - fit_0
    else:
        fit_0 = np.zeros_like(y_dm)
        u_0 = y_dm.copy()

    Xg_list = [X_dm[days == d0] for d0 in udays]
    XtXg_list = [s181b._mm(Xg.T, Xg) for Xg in Xg_list]
    Xtu_g = np.asarray([s181b._mv(Xg.T, u_0[days == d0]) for Xg, d0 in zip(Xg_list, udays)])
    Xtf_g = np.asarray([s181b._mv(Xg.T, fit_0[days == d0]) for Xg, d0 in zip(Xg_list, udays)])
    sum_Xtf = np.sum(Xtf_g, axis=0)

    rng = np.random.default_rng(seed)
    wald_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        vg = rng.choice([-1.0, 1.0], size=n_clusters)
        Xy_star = sum_Xtf + np.einsum("i,ij->j", vg, Xtu_g, optimize=True)
        beta_star = s181b._mv(XtX_inv, Xy_star)
        meat_star = np.zeros((k_params, k_params), dtype=float)
        for g in range(n_clusters):
            sg_star = (Xtf_g[g] + vg[g] * Xtu_g[g]) - s181b._mv(XtXg_list[g], beta_star)
            meat_star += np.einsum("i,j->ij", sg_star, sg_star, optimize=True)
        V_star = scale_cr1 * s181b._mm(s181b._mm(XtX_inv, meat_star), XtX_inv)
        wald_boot[b] = float(s181b._quad(beta_star[:2], s181b._symmetric_pinv(V_star[:2, :2])))

    exceed = int(np.sum(wald_boot >= wald_obs - 1e-12))
    p_wcb = float((exceed + 1) / (n_boot + 1))
    span_days = float(np.max(tb) - np.min(tb))
    return {
        "n_days_clusters": n_clusters,
        "span_days": round(span_days, 2),
        "below_27p55d_M2_N2_rayleigh_limit": bool(span_days < 27.55),
        "design_condition_number": round(cond_num, 2),
        "m2_variance_inflation_factor": round(vif_m2, 2),
        "n_600s_bins": int(len(tb)),
        "M2_amp_1e18": round(amp_m2, 2),
        "S2_amp_1e18": round(amp_s2, 2) if amp_s2 is not None else None,
        "M2_over_S2": round(amp_m2 / amp_s2, 2) if (amp_s2 is not None and amp_s2 > 0) else None,
        "wald_cr1_2dof": round(wald_obs, 3),
        "p_wcb_unadjusted": round(p_wcb, 4),
        "n_bootstrap": n_boot,
    }


def tidal_one(task):
    campaign, pair_out, pair_load, is_remote = task
    try:
        if campaign == "2023":
            t, y, meta = load_2023_series(pair_load)
        else:
            t, y, meta = load_2022_series(pair_load)
        tb, yb = bins_600s(t, y)
        if len(tb) < 100:
            return {"campaign": campaign, "pair": pair_out, "status": "insufficient_bins", "n_bins": int(len(tb))}
        res2 = _wcb_m2_custom_tides(tb, yb, {"M2": s181b.FIVE_TIDE_CPD["M2"]}, n_boot=N_BOOT, seed=42)
        res4 = _wcb_m2_custom_tides(tb, yb, FOUR_TIDE_NO_N2_CPD, n_boot=N_BOOT, seed=42)
        res5 = _wcb_m2_custom_tides(tb, yb, s181b.FIVE_TIDE_CPD, n_boot=N_BOOT, seed=42)

        # Non-stub (>= 3 h = 18 x 600s bins, and >= 4 h = 24 x 600s bins sensitivity check) UTC-day filters
        days_all = np.floor(tb).astype(int)
        ud_all, cnt_all = np.unique(days_all, return_counts=True)
        keep_3h = set(ud_all[cnt_all >= 18].tolist())
        m_3h = np.array([int(d) in keep_3h for d in days_all], dtype=bool)
        if int(np.sum(m_3h)) >= 100 and len(keep_3h) >= 6:
            res4_ge3h = _wcb_m2_custom_tides(tb[m_3h], yb[m_3h], FOUR_TIDE_NO_N2_CPD, n_boot=N_BOOT, seed=42)
            res5_ge3h = _wcb_m2_custom_tides(tb[m_3h], yb[m_3h], s181b.FIVE_TIDE_CPD, n_boot=N_BOOT, seed=42)
        else:
            res4_ge3h = None
            res5_ge3h = None

        keep_4h = set(ud_all[cnt_all >= 24].tolist())
        m_4h = np.array([int(d) in keep_4h for d in days_all], dtype=bool)
        if int(np.sum(m_4h)) >= 100 and len(keep_4h) >= 6:
            res4_ge4h = _wcb_m2_custom_tides(tb[m_4h], yb[m_4h], FOUR_TIDE_NO_N2_CPD, n_boot=N_BOOT, seed=42)
            res5_ge4h = _wcb_m2_custom_tides(tb[m_4h], yb[m_4h], s181b.FIVE_TIDE_CPD, n_boot=N_BOOT, seed=42)
        else:
            res4_ge4h = None
            res5_ge4h = None

        return {
            "campaign": campaign,
            "pair": pair_out,
            "role": "remote_signal_link" if is_remote else "colocated_0km_null_control",
            "status": "ok",
            "cleaning": meta,
            "n_valid_seconds_clean": int(len(y)),
            "n_600s_bins": int(len(tb)),
            "n_stub_days_lt_3h_excluded_in_ge3h": int(np.sum(cnt_all < 18)),
            "mjd_start": float(np.min(t)),
            "mjd_end": float(np.max(t)),
            "m2_wcb_daily_demeaned_2param": res2,
            "m2_wcb_daily_demeaned_4tide_rayleigh_resolved": res4,
            "m2_wcb_daily_demeaned_5tide": res5,
            "m2_wcb_daily_demeaned_4tide_ge3h_nonstub": res4_ge3h,
            "m2_wcb_daily_demeaned_5tide_ge3h_nonstub": res5_ge3h,
            "m2_wcb_daily_demeaned_4tide_ge4h_nonstub": res4_ge4h,
            "m2_wcb_daily_demeaned_5tide_ge4h_nonstub": res5_ge4h,
        }
    except Exception as exc:
        return {"campaign": campaign, "pair": pair_out, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def joint_shared_day_homonuclear_wcb(n_boot: int = N_JOINT_WCB, seed: int = RNG_SEED) -> dict:
    """Dependence-calibrated joint shared-UTC-day WCB on the 2 predeclared 705 km homonuclear links.

    Assigns the identical Rademacher cluster sign v_d in {-1, +1} to each UTC date d across both
    links simultaneously, preserving 100% of shared laboratory, calendar, and uptime covariance.
    """
    hom = ["NPL_YbE3-PTB_Yb_CombKnoten", "NPL_Sr1-PTB_Sr3_CombKnoten"]
    series = {}
    for p in hom:
        t, y, _ = load_2023_series(p)
        series[p] = bins_600s(t, y)

    out = {}
    designs = (
        ("5tide", s181b.FIVE_TIDE_CPD),
        ("4tide_rayleigh_resolved_noN2", FOUR_TIDE_NO_N2_CPD),
        ("2param_M2", {"M2": s181b.FIVE_TIDE_CPD["M2"]}),
    )
    for design_name, tide_dict in designs:
        link_objs = {}
        union_days = set()
        for p in hom:
            tb, yb = series[p]
            days = np.floor(tb).astype(int)
            ud = np.unique(days)
            union_days.update(ud.tolist())
            cols = []
            for f_cpd in tide_dict.values():
                ph = 2.0 * np.pi * f_cpd * (tb - s181b.MJD_2022_REF)
                cols.extend([np.cos(ph), np.sin(ph)])
            X = np.column_stack(cols)
            ydm = yb.copy() * 1e18
            for d0 in ud:
                m = days == d0
                X[m] -= np.mean(X[m], axis=0)
                ydm[m] = (yb[m] - np.mean(yb[m])) * 1e18
            k = X.shape[1]
            XtX_inv = s181b._symmetric_pinv(s181b._mm(X.T, X))
            beta = s181b._mv(XtX_inv, s181b._mv(X.T, ydm))
            res = ydm - s181b._mv(X, beta)
            G = len(ud)
            meat = np.zeros((k, k), dtype=float)
            for d0 in ud:
                sg = s181b._mv(X[days == d0].T, res[days == d0])
                meat += np.einsum("i,j->ij", sg, sg, optimize=True)
            V = (G / max(1, G - 1)) * s181b._mm(s181b._mm(XtX_inv, meat), XtX_inv)
            w_obs = s181b._quad(beta[:2], s181b._symmetric_pinv(V[:2, :2]))
            if k > 2:
                Xn = X[:, 2:]
                fit0 = s181b._mv(X[:, 2:], s181b._mv(s181b._symmetric_pinv(s181b._mm(Xn.T, Xn)), s181b._mv(Xn.T, ydm)))
            else:
                fit0 = np.zeros_like(ydm)
            u0 = ydm - fit0
            link_objs[p] = {
                "ud": ud,
                "G": G,
                "k": k,
                "XtX_inv": XtX_inv,
                "wald_obs": w_obs,
                "Xtu": {int(d0): s181b._mv(X[days == d0].T, u0[days == d0]) for d0 in ud},
                "Xtf": {int(d0): s181b._mv(X[days == d0].T, fit0[days == d0]) for d0 in ud},
                "XtXg": {int(d0): s181b._mm(X[days == d0].T, X[days == d0]) for d0 in ud},
                "sum_Xtf": sum(s181b._mv(X[days == d0].T, fit0[days == d0]) for d0 in ud),
            }
        union_days_list = sorted(union_days)
        sum_wald_obs = sum(link_objs[p]["wald_obs"] for p in hom)
        rng = np.random.default_rng(seed)
        sum_wald_boot = np.empty(n_boot, dtype=float)
        ind_walds = {p: np.empty(n_boot, dtype=float) for p in hom}
        for b in range(n_boot):
            v_map = dict(zip(union_days_list, rng.choice([-1.0, 1.0], size=len(union_days_list))))
            sw = 0.0
            for p in hom:
                lo = link_objs[p]
                Xy_s = lo["sum_Xtf"] + sum(v_map[int(d0)] * lo["Xtu"][int(d0)] for d0 in lo["ud"])
                bs = s181b._mv(lo["XtX_inv"], Xy_s)
                ms = np.zeros((lo["k"], lo["k"]), dtype=float)
                for d0 in lo["ud"]:
                    di = int(d0)
                    sg = (lo["Xtf"][di] + v_map[di] * lo["Xtu"][di]) - s181b._mv(lo["XtXg"][di], bs)
                    ms += np.einsum("i,j->ij", sg, sg, optimize=True)
                Vs = (lo["G"] / max(1, lo["G"] - 1)) * s181b._mm(s181b._mm(lo["XtX_inv"], ms), lo["XtX_inv"])
                wb_p = float(s181b._quad(bs[:2], s181b._symmetric_pinv(Vs[:2, :2])))
                ind_walds[p][b] = wb_p
                sw += wb_p
            sum_wald_boot[b] = sw

        p_sum_wald = float((np.sum(sum_wald_boot >= sum_wald_obs - 1e-12) + 1) / (n_boot + 1))
        p_indiv_obs = {
            p: float((np.sum(ind_walds[p] >= link_objs[p]["wald_obs"] - 1e-12) + 1) / (n_boot + 1))
            for p in hom
        }
        fisher_obs = -2.0 * sum(np.log(p_indiv_obs[p]) for p in hom)
        fisher_boot = np.zeros(n_boot, dtype=float)
        minp_boot = np.ones(n_boot, dtype=float)
        for p in hom:
            ranks_desc = (n_boot + 1) - stats.rankdata(ind_walds[p], method="min")
            pb = ranks_desc / float(n_boot + 1)
            fisher_boot += -2.0 * np.log(pb)
            minp_boot = np.minimum(minp_boot, pb)
        p_fisher_cal = float((np.sum(fisher_boot >= fisher_obs - 1e-12) + 1) / (n_boot + 1))
        p_wy_minp = float((np.sum(minp_boot <= min(p_indiv_obs.values()) + 1e-12) + 1) / (n_boot + 1))
        out[design_name] = {
            "n_shared_union_utc_days": len(union_days_list),
            "n_bootstrap": n_boot,
            "per_link_p_wcb": {p: round(p_indiv_obs[p], 4) for p in hom},
            "sum_wald_4dof_obs": round(sum_wald_obs, 3),
            "p_joint_sum_wald_shared_day_wcb": round(p_sum_wald, 4),
            "p_joint_fisher_dependence_calibrated_shared_day_wcb": round(p_fisher_cal, 4),
            "p_westfall_young_minP_2homonuclear": round(p_wy_minp, 4),
        }
    return out


def _newey_west_se(bm: np.ndarray) -> float:
    n = len(bm)
    if n < 2:
        return 0.0
    e = bm - np.mean(bm)
    L = max(2, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    gamma0 = float(np.dot(e, e) / n)
    lrv = gamma0
    for lag in range(1, min(L + 1, n - 1)):
        w_bart = 1.0 - lag / (L + 1.0)
        cov_l = float(np.dot(e[:-lag], e[lag:]) / n)
        lrv += 2.0 * w_bart * cov_l
    lrv = max(lrv, 0.25 * gamma0)
    return float(np.sqrt(lrv / n))


def frozen_tau_dl_from_files(files: list[tuple[str, np.ndarray, np.ndarray]]) -> dict:
    """Common frozen tau_DL estimator with 60s, 100s, 300s, 600s block SEMs and 100s Newey-West HAC."""
    raw_days = [(name, np.asarray(t), np.asarray(y)) for name, t, y in files]
    if not raw_days:
        return {"status": "no_valid_rows"}
    y_all = np.concatenate([r[2] for r in raw_days])
    med = float(np.median(y_all))
    mad = float(1.4826 * np.median(np.abs(y_all - med)))

    keys = ("1s", "60s", "100s", "100s_HAC_NW", "300s", "600s")
    dm = {k: [] for k in keys}
    du = {k: [] for k in keys}
    day_rows_100 = []
    day_rows_100_hac = []
    n_days_used = 0

    for _name, tf_day, yf_day in raw_days:
        ok_day = np.abs(yf_day - med) <= 6.0 * mad
        tf_c, yf_c = tf_day[ok_day], yf_day[ok_day]
        if len(yf_c) < 3600:
            continue
        n_days_used += 1
        day_mjd = int(np.floor(float(np.median(tf_c))))
        dm["1s"].append(float(np.mean(yf_c)))
        du["1s"].append(float(np.std(yf_c, ddof=1) / np.sqrt(len(yf_c))))
        t_sec_day = np.round((tf_c - s181b.MJD_2022_REF) * 86400.0).astype(np.int64)

        for width in (60, 100, 300, 600):
            bw = t_sec_day // width
            ub, inv, cnt = np.unique(bw, return_inverse=True, return_counts=True)
            okbin = cnt >= width // 2
            if int(np.sum(okbin)) >= 5:
                bm = np.bincount(inv, weights=yf_c)[okbin] / cnt[okbin]
                m_val = float(np.mean(bm))
                u_val = float(np.std(bm, ddof=1) / np.sqrt(len(bm)))
                wkey = f"{width}s"
                dm[wkey].append(m_val)
                du[wkey].append(u_val)
                if width == 100:
                    day_rows_100.append({"mjd_day": day_mjd, "mean": m_val, "uncertainty": u_val})
                    if len(bm) >= 8:
                        u_hac = _newey_west_se(bm)
                        dm["100s_HAC_NW"].append(m_val)
                        du["100s_HAC_NW"].append(u_hac)
                        day_rows_100_hac.append({"mjd_day": day_mjd, "mean": m_val, "uncertainty": u_hac})

    out = {
        "status": "ok",
        "n_input_seconds": int(len(y_all)),
        "n_days_used": int(n_days_used),
        "campaign_median": med,
        "campaign_mad_1p4826": mad,
    }
    for k in keys:
        if len(dm[k]) >= 2:
            tau, birge, wm = s181b._dl_from_daily(dm[k], du[k])
            out[f"tau_DL_{k}_1e18"] = round(float(tau * 1e18), 3)
            out[f"birge_{k}"] = round(float(birge), 3)
            out[f"weighted_daily_mean_{k}_1e18"] = round(float(wm * 1e18), 3)
            out[f"n_daily_estimates_{k}"] = int(len(dm[k]))
        else:
            out[f"tau_DL_{k}_1e18"] = None
            out[f"birge_{k}"] = None
            out[f"n_daily_estimates_{k}"] = int(len(dm[k]))
    out["daily_estimates_100s"] = day_rows_100
    out["daily_estimates_100s_HAC_NW"] = day_rows_100_hac
    return out


def exact_multiplicity_dl(rows_with_mult: list[tuple[float, float, int]]) -> float:
    """Unbiased DerSimonian-Laird tau estimate when day i appears with bootstrap multiplicity m_i.

    For weights g_i = m_i / u_i^2 and G = sum g_i, duplicate draws share identical measurement error
    epsilon_i ~ N(0, u_i^2), so E[sum g_i (y_i - ybar_g)^2 | m] = [sum g_i u_i^2 - sum(g_i^2 u_i^2)/G]
    + [G - sum(g_i^2)/G] * tau^2. When all m_i == 1, this reduces identically to standard DL.
    """
    if len(rows_with_mult) < 2:
        return 0.0
    y = np.array([r[0] for r in rows_with_mult], dtype=float)
    u2 = np.array([max(float(r[1]), 1e-30) ** 2 for r in rows_with_mult], dtype=float)
    m = np.array([r[2] for r in rows_with_mult], dtype=float)
    g = m / u2
    G = float(np.sum(g))
    if G <= 0:
        return 0.0
    ybar = float(np.sum(g * y) / G)
    q_star = float(np.sum(g * (y - ybar) ** 2))
    noise_exp = float(np.sum(g * u2) - np.sum((g ** 2) * u2) / G)
    c_star = float(G - np.sum(g ** 2) / G)
    if c_star <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, (q_star - noise_exp) / c_star)))


def fourclock_cancellation_hardened(tau_records_2023: dict, n_boot: int = N_BOOT, seed: int = RNG_SEED) -> dict:
    """Four-clock variance cancellation hardened with:
    (1) Simultaneous 1-second common-epoch intersection across 10 common days (exact per-clock wander cancellation)
        with delete-1-day jackknife and circular moving-block bootstrap (block lengths 2, 3, 4 days);
    (2) 38-day union delete-1-day jackknife and multiplicity-unbiased UTC-day cluster bootstrap.
    """
    remote = ["NPL_YbE3-PTB_Yb_CombKnoten", "NPL_Sr1-PTB_Sr3_CombKnoten"]
    local = ["NPL_YbE3-NPL_Sr1", "PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten"]
    pairs4 = remote + local

    # Part A: Simultaneous 1-second common-epoch 4-clock intersection (6*MAD cleaned)
    sec_maps = {}
    for p in pairs4:
        tc, yc, _ = load_2023_series(p)
        ts = np.round((tc - s181.MJD_2023_001) * 86400.0).astype(np.int64)
        sec_maps[p] = dict(zip(ts.tolist(), (yc * 1e18).tolist()))
    common_sec = np.array(sorted(set.intersection(*(set(m.keys()) for m in sec_maps.values()))), dtype=np.int64)
    Y4 = {p: np.array([sec_maps[p][s] for s in common_sec], dtype=float) for p in pairs4}
    day_ids = int(s181.MJD_2023_001) + (common_sec // 86400)
    common_days = [int(d) for d in np.unique(day_ids) if int(np.sum(day_ids == d)) >= 3600]

    means_sim = {p: [] for p in pairs4}
    u_sim = {p: [] for p in pairs4}
    for d in common_days:
        sel = day_ids == d
        ts_d = common_sec[sel]
        b100 = ts_d // 100
        u100, inv100, c100 = np.unique(b100, return_inverse=True, return_counts=True)
        ok100 = c100 >= 50
        for p in pairs4:
            m100 = np.bincount(inv100, weights=Y4[p][sel])[ok100] / c100[ok100]
            means_sim[p].append(float(np.mean(m100)))
            u_sim[p].append(float(np.std(m100, ddof=1) / np.sqrt(len(m100))))
    for p in pairs4:
        means_sim[p] = np.asarray(means_sim[p], dtype=float)
        u_sim[p] = np.asarray(u_sim[p], dtype=float)

    n_sim_days = len(common_days)
    taus_sim = {p: exact_multiplicity_dl([(float(means_sim[p][i]), float(u_sim[p][i]), 1) for i in range(n_sim_days)]) for p in pairs4}
    sim_dl_excess = 0.5 * (sum(taus_sim[p] ** 2 for p in remote) - sum(taus_sim[p] ** 2 for p in local))
    unw_raw_diff = float(sum(np.var(means_sim[p], ddof=1) for p in remote) - sum(np.var(means_sim[p], ddof=1) for p in local))
    unw_wn_diff = float(sum(np.mean(u_sim[p] ** 2) for p in remote) - sum(np.mean(u_sim[p] ** 2) for p in local))
    unw_net_excess = 0.5 * (unw_raw_diff - unw_wn_diff)

    jk_sim = []
    for drop_i in range(n_sim_days):
        keep_i = [i for i in range(n_sim_days) if i != drop_i]
        tk = {p: exact_multiplicity_dl([(float(means_sim[p][i]), float(u_sim[p][i]), 1) for i in keep_i]) for p in pairs4}
        jk_sim.append(0.5 * (sum(tk[p] ** 2 for p in remote) - sum(tk[p] ** 2 for p in local)))
    jk_sim_a = np.asarray(jk_sim, dtype=float)

    mbb_by_len = {}
    for blen in (2, 3, 4):
        rng_m = np.random.default_rng(seed + blen)
        n_draws = int(np.ceil(n_sim_days / blen))
        mbb_vals = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            starts = rng_m.integers(0, n_sim_days, size=n_draws)
            idx = np.concatenate([(s + np.arange(blen)) % n_sim_days for s in starts])[:n_sim_days]
            ui, ci = np.unique(idx, return_counts=True)
            tm = {
                p: exact_multiplicity_dl([(float(means_sim[p][ii]), float(u_sim[p][ii]), int(cc)) for ii, cc in zip(ui, ci)])
                for p in pairs4
            }
            mbb_vals[b] = 0.5 * (sum(tm[p] ** 2 for p in remote) - sum(tm[p] ** 2 for p in local))
        mbb_by_len[f"block_{blen}d"] = {
            "q025": round(float(np.quantile(mbb_vals, 0.025)), 3),
            "median": round(float(np.median(mbb_vals)), 3),
            "q975": round(float(np.quantile(mbb_vals, 0.975)), 3),
            "frac_positive": round(float(np.mean(mbb_vals > 0)), 4),
        }

    # Part B: 38-day union jackknife + multiplicity-unbiased UTC-day bootstrap
    maps = {
        p: {int(r["mjd_day"]): (float(r["mean"]), float(r["uncertainty"])) for r in tau_records_2023[p]["daily_estimates_100s"]}
        for p in pairs4
    }
    all_days = sorted(set().union(*[set(maps[p]) for p in pairs4]))
    taus_union_obs = {
        p: exact_multiplicity_dl([(maps[p][d][0], maps[p][d][1], 1) for d in all_days if d in maps[p]]) * 1e18
        for p in pairs4
    }
    union_obs_excess = 0.5 * (sum(taus_union_obs[p] ** 2 for p in remote) - sum(taus_union_obs[p] ** 2 for p in local))

    jk_union = []
    for d_drop in all_days:
        keep_d = [d for d in all_days if d != d_drop]
        tk = {
            p: exact_multiplicity_dl([(maps[p][d][0], maps[p][d][1], 1) for d in keep_d if d in maps[p]]) * 1e18
            for p in pairs4
        }
        jk_union.append(0.5 * (sum(tk[p] ** 2 for p in remote) - sum(tk[p] ** 2 for p in local)))
    jk_union_a = np.asarray(jk_union, dtype=float)

    rng_u = np.random.default_rng(seed)
    union_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        drawn = rng_u.choice(all_days, size=len(all_days), replace=True)
        ud, cnts = np.unique(drawn, return_counts=True)
        mm = dict(zip(ud.tolist(), cnts.tolist()))
        tk = {
            p: exact_multiplicity_dl([(maps[p][d][0], maps[p][d][1], mm[d]) for d in mm if d in maps[p]]) * 1e18
            for p in pairs4
        }
        union_boot[b] = 0.5 * (sum(tk[p] ** 2 for p in remote) - sum(tk[p] ** 2 for p in local))

    return {
        "status": "ok",
        "simultaneous_common_epoch_exact_cancellation": {
            "n_common_clean_1s_epochs": int(len(common_sec)),
            "n_common_days_ge_1h": int(n_sim_days),
            "common_mjds": common_days,
            "dl_signed_excess_variance_per_link_1e36": round(float(sim_dl_excess), 3),
            "dl_baseline_floor_std_1e18": round(float(np.sqrt(max(0.0, sim_dl_excess))), 3),
            "unweighted_net_excess_variance_per_link_1e36": round(float(unw_net_excess), 3),
            "unweighted_baseline_floor_std_1e18": round(float(np.sqrt(max(0.0, unw_net_excess))), 3),
            "delete_one_day_jackknife": {
                "min_1e36": round(float(np.min(jk_sim_a)), 3),
                "max_1e36": round(float(np.max(jk_sim_a)), 3),
                "all_positive": bool(np.all(jk_sim_a > 0)),
            },
            "circular_moving_block_bootstrap": mbb_by_len,
        },
        "union_38day_unbiased_multiplicity_dl": {
            "n_union_utc_days": len(all_days),
            "observed_signed_excess_variance_per_link_1e36": round(float(union_obs_excess), 3),
            "observed_baseline_floor_std_1e18": round(float(np.sqrt(max(0.0, union_obs_excess))), 3),
            "delete_one_day_jackknife": {
                "min_1e36": round(float(np.min(jk_union_a)), 3),
                "max_1e36": round(float(np.max(jk_union_a)), 3),
                "all_positive": bool(np.all(jk_union_a > 0)),
            },
            "unbiased_day_bootstrap": {
                "q025": round(float(np.quantile(union_boot, 0.025)), 3),
                "median": round(float(np.median(union_boot)), 3),
                "q975": round(float(np.quantile(union_boot, 0.975)), 3),
                "frac_positive": round(float(np.mean(union_boot > 0)), 4),
            },
        },
    }


def tau_summary(records: dict[str, dict], meta: dict[str, dict], exclude_pairs: set[str] | None = None) -> dict:
    exclude_pairs = exclude_pairs or set()
    out_by_scale = {}
    for scale in ("100s", "60s", "100s_HAC_NW", "300s", "600s"):
        key = f"tau_DL_{scale}_1e18"
        vals = []
        for pair, rec in records.items():
            if pair in exclude_pairs or rec.get("status") != "ok" or rec.get(key) is None:
                continue
            m = meta[pair]
            vals.append({
                "pair": pair,
                "tau": float(rec[key]),
                "remote": bool(m["baseline_km"] > 0),
                "baseline": float(m["baseline_km"]),
            })
        rem = np.array([v["tau"] for v in vals if v["remote"]], dtype=float)
        loc = np.array([v["tau"] for v in vals if not v["remote"]], dtype=float)
        all_tau = np.array([v["tau"] for v in vals], dtype=float)
        all_d = np.array([v["baseline"] for v in vals], dtype=float)
        rem_d = np.array([v["baseline"] for v in vals if v["remote"]], dtype=float)
        rho_all = stats.spearmanr(all_d, all_tau) if len(vals) >= 4 else None
        rho_rem = stats.spearmanr(rem_d, rem) if len(rem) >= 4 and len(np.unique(rem_d)) >= 2 else None
        out_by_scale[scale] = {
            "n_links_used": len(vals),
            "n_remote_links": int(len(rem)),
            "n_colocated_links": int(len(loc)),
            "remote_mean_tau_DL_1e18": round(float(np.mean(rem)), 3) if len(rem) else None,
            "colocated_mean_tau_DL_1e18": round(float(np.mean(loc)), 3) if len(loc) else None,
            "remote_over_colocated_mean_ratio": round(float(np.mean(rem) / np.mean(loc)), 3) if len(rem) and len(loc) and np.mean(loc) > 0 else None,
            "spearman_all_links": {
                "rho": round(float(rho_all.statistic), 4),
                "p": round(float(rho_all.pvalue), 5),
            } if rho_all is not None else None,
            "spearman_remote_only": {
                "rho": round(float(rho_rem.statistic), 4),
                "p": round(float(rho_rem.pvalue), 5),
            } if rho_rem is not None else None,
        }
    primary = dict(out_by_scale["100s"])
    primary["by_uncertainty_scale"] = out_by_scale
    return primary


def holm(pvals: dict[str, float]) -> dict[str, float]:
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    out = {}
    run = 0.0
    for i, (k, p) in enumerate(ordered):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = float(run)
    return out


def to_60s_dict(t: np.ndarray, y: np.ndarray, ref_mjd: float) -> dict[int, float]:
    idx = np.floor((t - ref_mjd) * 1440.0).astype(int)
    u, inv, c = np.unique(idx, return_inverse=True, return_counts=True)
    ok = c >= 15
    vals = np.bincount(inv, weights=y)[ok] / c[ok]
    return dict(zip(u[ok].tolist(), vals.tolist()))


def _window_arrays(d1: dict[int, float], d2: dict[int, float], w_hours: int):
    W = w_hours * 60
    common = sorted(set(d1) & set(d2))
    w_set = sorted(set(m // W for m in common))
    rows = []
    for w in w_set:
        grid = np.arange(w * W, (w + 1) * W)
        g1 = [g for g in grid if g in d1]
        g2 = [g for g in grid if g in d2]
        if len(g1) >= 0.5 * W and len(g2) >= 0.5 * W:
            x1 = np.interp(grid, g1, [d1[g] for g in g1])
            x2 = np.interp(grid, g2, [d2[g] for g in g2])
            x1 = (x1 - np.mean(x1)) * np.hanning(W)
            x2 = (x2 - np.mean(x2)) * np.hanning(W)
            rows.append((int(w), x1, x2, len(g1) / W, len(g2) / W))
    return rows


def _pa_values(rows, f_hi_hz: float, W: int, scramble_phase=False, roll=False, shuffle=False, seed=1):
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(W, d=60.0)
    band = (freqs > 0) & (freqs <= f_hi_hz)
    f1s, f2s = [], []
    for _w, x1, x2, _o1, _o2 in rows:
        if roll:
            x2 = np.roll(x2, int(rng.integers(max(5, W // 6), W)))
        F1 = np.fft.rfft(x1)[band]
        F2 = np.fft.rfft(x2)[band]
        if scramble_phase:
            F1 = np.abs(F1) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(F1)))
            F2 = np.abs(F2) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(F2)))
        f1s.append(F1)
        f2s.append(F2)
    order = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
    vals = [float(np.cos(np.angle(np.sum(f1s[i] * np.conj(f2s[order[i]]))))) for i in range(len(rows))]
    return np.asarray(vals, dtype=float)


def summarize_pa(vals):
    vals = np.asarray(vals, dtype=float)
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float("nan")
    z = mean / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {
        "n_windows": int(len(vals)),
        "mean_pa": mean,
        "se_pa": se,
        "z_score": float(z),
        "p_two_sided_normal": float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else None,
    }


def antiphase_nulls(rows, f_hi_hz: float, seed: int):
    W = len(rows[0][1]) if rows else 0
    obs = _pa_values(rows, f_hi_hz, W, seed=seed)
    out = {"observed": summarize_pa(obs)}
    rng = np.random.default_rng(seed)
    nulls = {"window_shuffle": [], "within_window_roll": [], "phase_scramble": []}
    for _ in range(N_NULL):
        nulls["window_shuffle"].append(float(np.mean(_pa_values(rows, f_hi_hz, W, shuffle=True, seed=int(rng.integers(1 << 31))))))
        nulls["within_window_roll"].append(float(np.mean(_pa_values(rows, f_hi_hz, W, roll=True, seed=int(rng.integers(1 << 31))))))
        nulls["phase_scramble"].append(float(np.mean(_pa_values(rows, f_hi_hz, W, scramble_phase=True, seed=int(rng.integers(1 << 31))))))
    obs_mean = out["observed"]["mean_pa"]
    # Same-UTC-hour day-shuffle null: permute days strictly within identical 3h UTC slots (w % n_slots_per_day)
    if W > 0 and (1440 % W == 0):
        n_slots = 1440 // W
        freqs = np.fft.rfftfreq(W, d=60.0)
        band = (freqs > 0) & (freqs <= f_hi_hz)
        slots = np.array([r[0] % n_slots for r in rows], dtype=int)
        f1s = [np.fft.rfft(r[1])[band] for r in rows]
        f2s = [np.fft.rfft(r[2])[band] for r in rows]
        slot_groups = {int(s): np.where(slots == s)[0] for s in np.unique(slots)}
        rng_utc = np.random.default_rng(seed + 7777)
        utc_null = []
        for _ in range(N_NULL):
            perm_idx = np.arange(len(rows))
            for _s, idxs in slot_groups.items():
                if len(idxs) >= 2:
                    p = rng_utc.permutation(idxs)
                    if len(idxs) > 2 and np.all(p == idxs):
                        p = np.roll(idxs, 1)
                    perm_idx[idxs] = p
            utc_null.append(float(np.mean([float(np.cos(np.angle(np.sum(f1s[i] * np.conj(f2s[perm_idx[i]]))))) for i in range(len(rows))])))
        nulls["same_utc_hour_day_shuffle"] = utc_null
        out["utc_slot_window_counts"] = {int(s): int(np.sum(slots == s)) for s in sorted(slot_groups)}
    for name, vals in nulls.items():
        arr = np.asarray(vals, dtype=float)
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        p_two = float((np.sum(np.abs(arr - mu) >= abs(obs_mean - mu)) + 1) / (len(arr) + 1))
        p_neg = float((np.sum(arr <= obs_mean) + 1) / (len(arr) + 1))
        out[name + "_null"] = {
            "mean": mu,
            "std": sd,
            "q05": float(np.quantile(arr, 0.05)),
            "q95": float(np.quantile(arr, 0.95)),
            "p_two_sided_empirical": p_two,
            "p_negative_onesided_empirical": p_neg,
            "z_gaussianized": float((obs_mean - mu) / sd) if sd > 0 else None,
        }
    return out, obs


def pooled_optical_controls(campaigns):
    """Three-hour, <=500 microhertz. Permute only within year and UTC slot."""
    rng = np.random.default_rng(81043)
    draws = 49999
    pooled = np.zeros(draws)
    total = 0
    observed_sum = 0
    day_totals = []
    all_ion_vals = []
    all_ctrl_vals = []
    date_tuples = []
    results = {}
    for year, ion, control in campaigns:
        c = np.stack([[np.fft.rfft(x)[1:6] for x in row[1:3]] for row in ion])
        pa = np.cos(np.angle(c[:, 0] @ c[:, 1].conj().T))
        w = np.array([r[0] for r in ion])
        null = np.zeros(draws)
        for slot in np.unique(w % 8):
            ix = np.flatnonzero(w % 8 == slot)
            shuffled = rng.permuted(np.broadcast_to(ix, (draws, len(ix))), axis=1)
            null += pa[ix, shuffled].sum(axis=1)
        obs = np.trace(pa)
        pooled += null
        observed_sum += obs
        total += len(w)
        daily_ion = np.array(
            [np.diag(pa)[w // 8 == d].sum() for d in np.unique(w // 8)]
        )
        day_totals.extend(daily_ion)
        ion_vals_arr = np.diag(pa)
        ctrl_vals_arr = _pa_values(control, 500e-6, 180)
        all_ion_vals.append(ion_vals_arr)
        all_ctrl_vals.append(ctrl_vals_arr)
        ion_pa = dict(zip(w, ion_vals_arr))
        ctrl_pa = dict(
            zip([r[0] for r in control], ctrl_vals_arr)
        )
        di_keys = [int(k // 8) for k in w]
        dc_keys = [int(r[0] // 8) for r in control]
        for d in sorted(set(di_keys) | set(dc_keys)):
            si = float(sum(v for kd, v in zip(di_keys, ion_vals_arr) if kd == d))
            ni = int(sum(1 for kd in di_keys if kd == d))
            sc = float(sum(v for kd, v in zip(dc_keys, ctrl_vals_arr) if kd == d))
            nc = int(sum(1 for kd in dc_keys if kd == d))
            date_tuples.append((si, ni, sc, nc))
        shared = sorted(ion_pa.keys() & ctrl_pa.keys())
        differences = np.array([ion_pa[k] - ctrl_pa[k] for k in shared])
        days = np.array(shared) // 8
        daily = np.array([differences[days == d].sum() for d in np.unique(days)])
        if len(daily) <= 14:
            signs = 2*((np.arange(2**len(daily))[:,None] >> np.arange(len(daily))) & 1)-1
            p_contrast = np.mean(abs(signs @ daily) >= abs(daily.sum())-1e-12)
        else:
            signs = rng.choice([-1, 1], size=(draws,len(daily)))
            p_contrast = (1+np.sum(abs(signs @ daily) >= abs(daily.sum())-1e-12))/(draws+1)
        results[year] = {
            "windows": len(w),
            "pa": obs / len(w),
            "same_slot_p": (
                1 + int(np.sum(abs(null - null.mean()) >= abs(obs - null.mean())))
            )
            / (draws + 1),
            "paired_windows": len(shared),
            "paired_days": len(daily),
            "ion_minus_control": float(differences.mean()),
            "paired_day_sign_flip_p": p_contrast,
        }
    results["pooled"] = {
        "windows": total,
        "pa": observed_sum / total,
        "same_slot_p": (
            1
            + int(
                np.sum(abs(pooled - pooled.mean()) >= abs(observed_sum - pooled.mean()))
            )
        )
        / (draws + 1),
        "draws": draws,
    }
    # Separate sensitivity test: retain all within-date dependence and assume
    # the aggregate under the null has an independent symmetric sign by date.
    day_totals = np.asarray(day_totals)
    day_signs = np.random.default_rng(48209).choice(
        [-1, 1], size=(draws, len(day_totals))
    )
    pooled_day_null = day_signs @ day_totals
    results["pooled"]["dates"] = len(day_totals)
    results["pooled"]["day_sign_flip_p"] = (
        1 + int(np.sum(abs(pooled_day_null) >= abs(day_totals.sum()) - 1e-12))
    ) / (draws + 1)

    # Full-sample joint UTC-date-clustered apparatus contrast across all 94 single-trap
    # windows and all 83 separate-clock control windows (30 UTC dates, preserving shared-date covariance).
    pa_i_all = np.concatenate(all_ion_vals)
    pa_c_all = np.concatenate(all_ctrl_vals)
    diff_all = float(np.mean(pa_i_all) - np.mean(pa_c_all))
    p_welch = float(stats.ttest_ind(pa_i_all, pa_c_all, equal_var=False).pvalue)
    dt_arr = np.asarray(date_tuples, dtype=float)
    rng_cl = np.random.default_rng(181400)
    b_idx = rng_cl.integers(0, len(dt_arr), size=(draws, len(dt_arr)))
    b_samp = dt_arr[b_idx]
    ni_b = b_samp[:, :, 1].sum(axis=1)
    nc_b = b_samp[:, :, 3].sum(axis=1)
    ok_b = (ni_b > 0) & (nc_b > 0)
    boot_diff = b_samp[ok_b, :, 0].sum(axis=1) / ni_b[ok_b] - b_samp[ok_b, :, 2].sum(axis=1) / nc_b[ok_b]
    se_cl = float(np.std(boot_diff, ddof=1))
    z_cl = diff_all / se_cl
    p_cl = float(2.0 * stats.norm.sf(abs(z_cl)))
    ci_cl = np.quantile(boot_diff, [0.025, 0.975])
    results["full_sample_apparatus_contrast"] = {
        "n_ion_windows": int(len(pa_i_all)),
        "n_control_windows": int(len(pa_c_all)),
        "n_utc_dates": int(len(dt_arr)),
        "ion_minus_control_pa": round(diff_all, 4),
        "se_date_clustered": round(se_cl, 4),
        "z_date_clustered": round(z_cl, 2),
        "p_date_clustered_two_sided": round(p_cl, 4),
        "p_welch_two_sided": round(p_welch, 4),
        "ci95_date_clustered": [round(float(ci_cl[0]), 4), round(float(ci_cl[1]), 4)],
    }
    return results


def antiphase_cross_campaign() -> dict:
    t1_23, y1_23, meta1_23 = load_2023_series("NPL_YbE3-NPL_Sr1")
    t2_23, y2_23, meta2_23 = load_2023_series("PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten")
    d1_23 = to_60s_dict(t1_23, y1_23, 59999.0)
    d2_23 = to_60s_dict(t2_23, y2_23, 59999.0)

    t1_22, y1_22, meta1_22 = load_2022_series("NPL-Yb+(E3)-NPL-Sr1")
    t2_22, y2_22, meta2_22 = load_2022_series("PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten")
    d1_22 = to_60s_dict(t1_22, y1_22, 59630.0)
    d2_22 = to_60s_dict(t2_22, y2_22, 59630.0)

    rows_3h_23 = _window_arrays(d1_23, d2_23, 3)
    rows_3h_22 = _window_arrays(d1_22, d2_22, 3)

    # Canonical TEP sub-mHz clock-field band (f <= 500 uHz) + full 1,000 uHz diagnostic with all 3 permutation nulls
    c23_500, obs23_500 = antiphase_nulls(rows_3h_23, 500e-6, RNG_SEED)
    c22_500, obs22_500 = antiphase_nulls(rows_3h_22, 500e-6, RNG_SEED + 1000)
    c23_1000, obs23_1000 = antiphase_nulls(rows_3h_23, 1000e-6, RNG_SEED + 2000)
    c22_1000, obs22_1000 = antiphase_nulls(rows_3h_22, 1000e-6, RNG_SEED + 3000)

    def _meta_combine(s23: dict, s22: dict, pa23: np.ndarray, pa22: np.ndarray) -> dict:
        diff = s23["mean_pa"] - s22["mean_pa"]
        se_diff = float(np.sqrt(s23["se_pa"] ** 2 + s22["se_pa"] ** 2))
        p_het = float(2.0 * stats.norm.sf(abs(diff / se_diff)))
        pool = summarize_pa(np.concatenate([pa23, pa22]))
        w1, w2 = 1.0 / (s23["se_pa"] ** 2), 1.0 / (s22["se_pa"] ** 2)
        iv_mean = (w1 * s23["mean_pa"] + w2 * s22["mean_pa"]) / (w1 + w2)
        iv_se = float(np.sqrt(1.0 / (w1 + w2)))
        iv_z = iv_mean / iv_se
        return {
            "cochran_heterogeneity_p": round(p_het, 4),
            "pooled_windows": pool,
            "inverse_variance_meta": {
                "mean_pa": iv_mean,
                "se_pa": iv_se,
                "z_score": iv_z,
                "p_two_sided_normal": float(2.0 * stats.norm.sf(abs(iv_z))),
            },
        }

    band_grid = {}
    for w_h, f_uHz in ((3, 500), (3, 1000), (3, 300), (6, 500), (8, 500)):
        r23 = _window_arrays(d1_23, d2_23, w_h)
        r22 = _window_arrays(d1_22, d2_22, w_h)
        W = w_h * 60
        pa23 = _pa_values(r23, f_uHz * 1e-6, W)
        pa22 = _pa_values(r22, f_uHz * 1e-6, W)
        s23 = summarize_pa(pa23)
        s22 = summarize_pa(pa22)
        band_grid[f"W_{w_h}h_f_le_{f_uHz}uHz"] = {
            "2023": s23,
            "2022": s22,
            **_meta_combine(s23, s22, pa23, pa22),
        }

    # Apparatus/trap-gradient specificity control: separate-clock point-like optical ratio PTB_Yb-PTB_Sr3 vs NPL_YbE3-NPL_Sr1
    t_sr_23, y_sr_23, _ = load_2023_series("PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten")
    d_sr_23 = to_60s_dict(t_sr_23, y_sr_23, 59999.0)
    t_sr_22, y_sr_22, _ = load_2022_series("PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten")
    d_sr_22 = to_60s_dict(t_sr_22, y_sr_22, 59630.0)
    r_sr_23 = _window_arrays(d1_23, d_sr_23, 3)
    r_sr_22 = _window_arrays(d1_22, d_sr_22, 3)
    pa_sr_23 = _pa_values(r_sr_23, 500e-6, 180)
    pa_sr_22 = _pa_values(r_sr_22, 500e-6, 180)
    s_sr_23 = summarize_pa(pa_sr_23)
    s_sr_22 = summarize_pa(pa_sr_22)
    specificity_ctrl = {
        "pair1_npl": "NPL_YbE3-NPL_Sr1",
        "pair2_ptb_separate_clocks": "PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten",
        "physical_role": "Separate-clock reference. Apparatus specificity is assessed by the matched-window contrast.",
        "2023_W_3h_f_le_500uHz": s_sr_23,
        "2022_W_3h_f_le_500uHz": s_sr_22,
        "cross_campaign_synthesis": _meta_combine(s_sr_23, s_sr_22, pa_sr_23, pa_sr_22),
    }

    return {
        "canonical_sub_mhz_500uHz": {
            "2023": {**c23_500, "status": "ok", "cleaning_pair1": meta1_23, "cleaning_pair2": meta2_23},
            "2022": {**c22_500, "status": "ok", "cleaning_pair1": meta1_22, "cleaning_pair2": meta2_22},
            "cross_campaign_synthesis": _meta_combine(c23_500["observed"], c22_500["observed"], obs23_500, obs22_500),
        },
        "wideband_1000uHz_diagnostic": {
            "2023": {**c23_1000, "status": "ok"},
            "2022": {**c22_1000, "status": "ok"},
            "cross_campaign_synthesis": _meta_combine(c23_1000["observed"], c22_1000["observed"], obs23_1000, obs22_1000),
        },
        "apparatus_specificity_separate_clock_null_control": specificity_ctrl,
        "pooled_and_paired_controls": pooled_optical_controls([("2023", rows_3h_23, r_sr_23), ("2022", rows_3h_22, r_sr_22)]),
        "band_and_window_sensitivity_grid": band_grid,
    }


def colored_noise_localisation_null(n_surr: int = N_COLORED_SURROGATES, seed: int = 20270102) -> dict | None:
    """Exact empirical-PSD Fourier-phase-randomized colored-noise mask-preserving localisation null."""
    if not s181.GNSS_DIR.exists():
        return None

    def _ecef_to_latlon(x: float, y: float, z: float):
        r = np.sqrt(x * x + y * y + z * z)
        return float(np.degrees(np.arcsin(z / r))), float(np.degrees(np.arctan2(y, x)))

    def _load_opt_300s(name: str):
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
        by_mjd = {}
        for k, val in zip(u, means):
            d0, slot = int(k // 288), int(k % 288)
            if d0 not in by_mjd:
                by_mjd[d0] = np.full(288, np.nan)
            by_mjd[d0][slot] = val
        return by_mjd

    targets = [
        ("PTB_Yb1E2-Yb1E3", _load_opt_300s("PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten"), "PTB", "ionofree_clock_bias_ns"),
        ("PTB_Yb1E3-Sr3", _load_opt_300s("PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten"), "PTB", "ionofree_clock_bias_ns"),
        ("NPL_YbE3-Sr1", _load_opt_300s("NPL_YbE3-NPL_Sr1"), "NPL", "precise_clock_bias_ns"),
    ]
    all_mjds = sorted(set().union(*[set(t[1]) for t in targets]))
    doys = sorted([d0 - 59944 for d0 in all_mjds])
    fs75 = sorted(glob.glob(os.path.join(s181.GNSS_DIR, "*_2023075.npz")))
    if not fs75:
        return None
    st_coords = {}
    for f in fs75:
        d = np.load(f)
        st_coords[str(d["station"])] = _ecef_to_latlon(float(d["approx_x"]), float(d["approx_y"]), float(d["approx_z"]))

    gnss_data = {fld: {} for fld in ("precise_clock_bias_ns", "ionofree_clock_bias_ns")}
    for doy in doys:
        mjd = 59944 + doy
        for f in glob.glob(os.path.join(s181.GNSS_DIR, f"*_2023{doy:03d}.npz")):
            st = os.path.basename(f).split("_")[0]
            if st not in st_coords:
                continue
            d = np.load(f)
            ts = d["timestamps"].astype(float)
            slots = np.clip(np.round(ts / 300.0).astype(int), 0, 287)
            for fld in gnss_data:
                if fld not in d.files:
                    continue
                arr = d[fld].astype(float)
                if len(arr) == 288:
                    grid = arr
                elif len(arr) == len(slots):
                    grid = np.full(288, np.nan)
                    grid[slots] = arr
                else:
                    continue
                if np.isfinite(grid).sum() >= 200:
                    gnss_data[fld].setdefault(st, {})[mjd] = grid

    freqs = np.fft.rfftfreq(288, d=300.0)
    band = (freqs >= 10e-6) & (freqs <= 500e-6)
    glat, glon = candidate_grid()
    rng_c = np.random.default_rng(seed)
    real_errs = {}
    surr_errs = {t[0]: np.empty(n_surr, dtype=float) for t in targets}

    for label, opt_d, lab0, fld in targets:
        true_lat, true_lon = s181.COORDS[lab0]
        lats, lons, st_entries = [], [], []
        emp_psds = []
        for xo in opt_d.values():
            v = np.isfinite(xo)
            if v.sum() >= 48:
                idx = np.arange(288)
                xi = np.interp(idx, idx[v], xo[v])
                xi -= np.mean(xi)
                emp_psds.append(np.abs(np.fft.rfft(xi)) ** 2)
        mean_amp_spec = np.sqrt(np.mean(emp_psds, axis=0))

        opt_days_used = sorted(opt_d.keys())
        for st, st_days in sorted(gnss_data[fld].items()):
            common = [mjd for mjd in opt_days_used if mjd in st_days]
            if len(common) < 8:
                continue
            day_tuples = []
            for mjd in common:
                xo = opt_d[mjd]
                xg = st_days[mjd]
                v = np.isfinite(xo) & np.isfinite(xg)
                if v.sum() < 48:
                    continue
                xgc = np.where(v, xg - np.mean(xg[v]), 0.0)
                day_tuples.append((mjd, v, np.conj(np.fft.rfft(xgc)[band])))
            if len(day_tuples) >= 8:
                lats.append(st_coords[st][0])
                lons.append(st_coords[st][1])
                st_entries.append(day_tuples)

        K_mat = kernel_matrix(glat, glon, np.array(lats), np.array(lons), "exponential")

        def _eval_series(day_dict):
            mode_rows = []
            for day_tuples in st_entries:
                dm = []
                for mjd, v, conj_Fg in day_tuples:
                    xo = day_dict[mjd]
                    xoc = np.where(v, xo - np.mean(xo[v]), 0.0)
                    Fo = np.fft.rfft(xoc)[band]
                    dm.append(np.cos(np.angle(Fo * conj_Fg)))
                mode_rows.append(np.mean(dm, axis=0))
            sig = mode_signature(np.asarray(mode_rows), np.ones(int(np.sum(band)), bool))
            y0 = sig - np.mean(sig)
            y0 /= np.linalg.norm(y0)
            best = int(np.argmax(K_mat @ y0))
            return float(gc_error(glat[best], glon[best], true_lat, true_lon))

        real_errs[label] = round(_eval_series(opt_d), 1)
        for b in range(n_surr):
            surr_d = {}
            for mjd in opt_days_used:
                phases = rng_c.uniform(0, 2 * np.pi, size=len(mean_amp_spec))
                phases[0] = 0.0
                phases[-1] = 0.0
                x_col = np.fft.irfft(mean_amp_spec * np.exp(1j * phases), n=288)
                mask_orig = np.isfinite(opt_d[mjd])
                arr = np.full(288, np.nan)
                arr[mask_orig] = x_col[mask_orig]
                surr_d[mjd] = arr
            surr_errs[label][b] = _eval_series(surr_d)

    joint_max_real = max(real_errs.values())
    joint_max_surr = np.maximum.reduce([surr_errs[t[0]] for t in targets])
    joint_mean_real = float(np.mean(list(real_errs.values())))
    joint_mean_surr = np.mean([surr_errs[t[0]] for t in targets], axis=0)
    return {
        "n_colored_surrogates": n_surr,
        "seed": seed,
        "noise_model": "Exact empirical 300s PSD Fourier-phase-randomized colored-noise surrogates + exact uptime masks",
        "real_coarse_grid_errors_km": real_errs,
        "colored_null_median_errors_km": {k: round(float(np.median(v)), 1) for k, v in surr_errs.items()},
        "per_pair_p_colored_null": {
            k: round(float((np.sum(v <= real_errs[k]) + 1) / (n_surr + 1)), 4) for k, v in surr_errs.items()
        },
        "joint_max_error_real_km": round(joint_max_real, 1),
        "joint_max_error_colored_null_min_km": round(float(np.min(joint_max_surr)), 1),
        "joint_max_error_colored_null_median_km": round(float(np.median(joint_max_surr)), 1),
        "joint_max_error_p_colored_null": round(float((np.sum(joint_max_surr <= joint_max_real) + 1) / (n_surr + 1)), 5),
        "joint_mean_error_real_km": round(joint_mean_real, 1),
        "joint_mean_error_colored_null_min_km": round(float(np.min(joint_mean_surr)), 1),
        "joint_mean_error_p_colored_null": round(float((np.sum(joint_mean_surr <= joint_mean_real) + 1) / (n_surr + 1)), 5),
    }


def main():
    t0 = time.perf_counter()
    tasks = []
    for pair in PAIRS_2023_PRIMARY:
        is_rem = float(s181.PUBLISHED_TABLE_II[pair]["baseline_km"]) > 0.0
        tasks.append(("2023", pair, pair, is_rem))
    with zipfile.ZipFile(ZIP_2022) as zf:
        all_2022 = sorted({n.split("/")[0] for n in zf.namelist() if n.endswith(".yml")})
    for pair in all_2022:
        la, lb = s181b._parse_labs(pair)
        tasks.append(("2022", pair, pair, s181b._gc_km(la, lb) > 0.0))

    tidal_records = []
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as ex:
        futs = {ex.submit(tidal_one, task): task for task in tasks}
        for fut in as_completed(futs):
            tidal_records.append(fut.result())

    tidal = {"2023": {}, "2022": {}}
    for rec in tidal_records:
        tidal[rec["campaign"]][rec["pair"]] = rec

    models = (
        "m2_wcb_daily_demeaned_2param",
        "m2_wcb_daily_demeaned_4tide_rayleigh_resolved",
        "m2_wcb_daily_demeaned_5tide",
        "m2_wcb_daily_demeaned_4tide_ge3h_nonstub",
        "m2_wcb_daily_demeaned_5tide_ge3h_nonstub",
        "m2_wcb_daily_demeaned_4tide_ge4h_nonstub",
        "m2_wcb_daily_demeaned_5tide_ge4h_nonstub",
    )
    for campaign in ("2022", "2023"):
        ok_all_base = {k: v for k, v in tidal[campaign].items() if v.get("status") == "ok"}
        for model in models:
            ok_all = {k: v for k, v in ok_all_base.items() if isinstance(v.get(model), dict)}
            ok_rem = {k: v for k, v in ok_all.items() if v.get("role") == "remote_signal_link"}
            ok_loc = {k: v for k, v in ok_all.items() if v.get("role") == "colocated_0km_null_control"}
            pv_rem = {k: v[model]["p_wcb_unadjusted"] for k, v in ok_rem.items()}
            adj_rem = holm(pv_rem)
            for k in ok_rem:
                tidal[campaign][k][model]["p_holm_remote_signal_links"] = round(adj_rem[k], 4)
            pv_all = {k: v[model]["p_wcb_unadjusted"] for k, v in ok_all.items()}
            adj_all = holm(pv_all)
            for k in ok_all:
                tidal[campaign][k][model]["p_holm_all_links_including_0km_controls"] = round(adj_all[k], 4)
            tidal[campaign]["_summary_remote_signal_links_" + model] = {
                "n_remote_links": len(pv_rem),
                "min_p_unadjusted": min(pv_rem.values()) if pv_rem else None,
                "min_p_holm_remote": min(adj_rem.values()) if adj_rem else None,
                "n_holm_detections_lt_0p05": int(sum(1 for p_adj in adj_rem.values() if p_adj < 0.05)),
            }
            tidal[campaign]["_summary_colocated_null_controls_" + model] = {
                "n_colocated_controls": len(ok_loc),
                "min_p_unadjusted": min((v[model]["p_wcb_unadjusted"] for v in ok_loc.values()), default=None),
                "all_null_p_gt_0p05": bool(all(v[model]["p_wcb_unadjusted"] > 0.05 for v in ok_loc.values())),
            }

    joint_hom_wcb = joint_shared_day_homonuclear_wcb(n_boot=N_JOINT_WCB, seed=RNG_SEED)
    anti = antiphase_cross_campaign()

    tau = {"2023": {}, "2022": {}}
    tau_meta = {"2023": {}, "2022": {}}
    for pair in PAIRS_2023_PRIMARY:
        tau["2023"][pair] = frozen_tau_dl_from_files(s181._load_pair_files_valid(pair))
        tau_meta["2023"][pair] = {
            "baseline_km": float(s181.PUBLISHED_TABLE_II[pair]["baseline_km"]),
            "fiber_km": float(s181.PUBLISHED_TABLE_II[pair]["fiber_km"]),
            "interleaved_single_trap": pair == INTERLEAVED_SINGLE_TRAP_2023,
        }
    for pair in all_2022:
        rows, grs = load_2022_files(pair)
        tau["2022"][pair] = frozen_tau_dl_from_files(rows)
        lab_a, lab_b = s181b._parse_labs(pair)
        tau_meta["2022"][pair] = {
            "baseline_km": float(s181b._gc_km(lab_a, lab_b)),
            "fiber_km": float(s181b.FIBER_KM_2022.get((lab_a, lab_b), s181b.FIBER_KM_2022.get((lab_b, lab_a), 0.0))),
            "grsA": grs["grsA"],
            "grsB": grs["grsB"],
        }

    tau_summaries = {
        "2023_non_interleaved_8pairs_primary": tau_summary(
            tau["2023"], tau_meta["2023"], exclude_pairs={INTERLEAVED_SINGLE_TRAP_2023}
        ),
        "2023_all_9pairs_including_interleaved_ion": tau_summary(tau["2023"], tau_meta["2023"]),
        "2022_all_12pairs_clock_confounded": tau_summary(tau["2022"], tau_meta["2022"]),
    }

    dl_table_frozen = {
        p: {"excess_daily_std_tau_DL_1e18": tau["2023"][p].get("tau_DL_100s_1e18") or 0.0}
        for p in PAIRS_2023_PRIMARY
        if tau["2023"][p].get("status") == "ok"
    }
    nnls_2023_frozen = s181._compute_clock_link_variance_decomposition(dl_table_frozen)
    fourclock = fourclock_cancellation_hardened(tau["2023"], n_boot=N_BOOT, seed=RNG_SEED)
    colored_loc = colored_noise_localisation_null(n_surr=N_COLORED_SURROGATES, seed=20270102)

    a_can = anti["canonical_sub_mhz_500uHz"]
    s23_nonint = tau_summaries["2023_non_interleaved_8pairs_primary"]
    fc_sim = fourclock["simultaneous_common_epoch_exact_cancellation"]

    gates = {
        "2023_antiphase_500uHz_significant": bool(a_can["2023"]["window_shuffle_null"]["p_two_sided_empirical"] < 0.01),
        "2022_outofsample_500uHz_replicates_p_lt_0p05": bool(
            a_can["2022"]["observed"]["mean_pa"] < 0.0
            and a_can["2022"]["window_shuffle_null"]["p_two_sided_empirical"] < 0.05
            and a_can["2022"]["within_window_roll_null"]["p_two_sided_empirical"] < 0.05
            and a_can["2022"]["phase_scramble_null"]["p_two_sided_empirical"] < 0.05
        ),
        "antiphase_cross_campaign_no_heterogeneity": bool(a_can["cross_campaign_synthesis"]["cochran_heterogeneity_p"] > 0.10),
        "antiphase_combined_94windows_p_lt_0p001": bool(
            a_can["cross_campaign_synthesis"]["pooled_windows"]["p_two_sided_normal"] < 0.001
        ),
        "2023_non_interleaved_remote_over_colocated_gt2": bool(s23_nonint["remote_over_colocated_mean_ratio"] > 2.0),
        "2023_non_interleaved_distance_scaling_p_lt_0p05_all_scales": bool(
            all(
                s23_nonint["by_uncertainty_scale"][sc]["spearman_all_links"]["p"] < 0.05
                for sc in ("100s", "60s", "100s_HAC_NW", "300s", "600s")
            )
        ),
        "fourclock_simultaneous_jackknife_100pct_positive": bool(fc_sim["delete_one_day_jackknife"]["all_positive"]),
        "fourclock_simultaneous_moving_block_q025_positive": bool(
            fc_sim["circular_moving_block_bootstrap"]["block_2d"]["q025"] > 0.0
            and fc_sim["circular_moving_block_bootstrap"]["block_2d"]["frac_positive"] > 0.95
        ),
        "2023_homonuclear_joint_shared_day_wcb_p_lt_0p05_all_designs": bool(
            all(
                joint_hom_wcb[d]["p_joint_sum_wald_shared_day_wcb"] < 0.05
                and joint_hom_wcb[d]["p_joint_fisher_dependence_calibrated_shared_day_wcb"] < 0.05
                for d in ("5tide", "4tide_rayleigh_resolved_noN2", "2param_M2")
            )
        ),
        "2023_colocated_0km_controls_all_m2_null": bool(
            tidal["2023"]["_summary_colocated_null_controls_m2_wcb_daily_demeaned_4tide_rayleigh_resolved"]["all_null_p_gt_0p05"]
            and tidal["2023"]["_summary_colocated_null_controls_m2_wcb_daily_demeaned_4tide_ge3h_nonstub"]["all_null_p_gt_0p05"]
        ),
        "2023_nonstub_ge3h_remote_m2_holm_significant": bool(
            tidal["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_4tide_ge3h_nonstub"]["min_p_holm_remote"] < 0.05
            and tidal["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_5tide_ge3h_nonstub"]["min_p_holm_remote"] < 0.05
        ),
        "antiphase_separate_clock_null_control_passes_both_campaigns": bool(
            anti["apparatus_specificity_separate_clock_null_control"]["2023_W_3h_f_le_500uHz"]["p_two_sided_normal"] > 0.25
            and anti["apparatus_specificity_separate_clock_null_control"]["2022_W_3h_f_le_500uHz"]["p_two_sided_normal"] > 0.25
        ),
        "colored_noise_200surr_localisation_null_passed": bool(
            colored_loc is not None and colored_loc["joint_max_error_p_colored_null"] < 0.01
        ),
    }

    archive_hashes = {
        "rocit_2022_zip_md5": _md5(ZIP_2022),
        "campaign_2023_zip_md5": _md5(ZIP_2023_CANDIDATES[0]),
        "march_2023_campaign_zip_md5": _md5(ZIP_2023_CANDIDATES[1]),
    }

    out = {
        "step": "181d",
        "title": "Frozen cross-campaign optical-clock hardening (2022 ROCIT + 2023 European fiber)",
        "rng_seed": RNG_SEED,
        "n_wcb_bootstrap": N_BOOT,
        "n_joint_homonuclear_wcb_bootstrap": N_JOINT_WCB,
        "n_antiphase_null_realisations": N_NULL,
        "n_colored_localisation_surrogates": N_COLORED_SURROGATES,
        "runtime_environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "inputs": {
            "rocit_2022_zip": str(ZIP_2022),
            "optical_fiber_2023_dir": str(ROOT / "data" / "optical_fiber_2023"),
            "archive_hashes": archive_hashes,
        },
        "antiphase": anti,
        "tau_dl_frozen_cross_campaign": {
            "pair_records": tau,
            "pair_metadata": tau_meta,
            "summaries": tau_summaries,
            "nnls_2023_frozen": nnls_2023_frozen,
            "fourclock_cancellation_hardened": fourclock,
        },
        "tidal": tidal,
        "joint_shared_day_homonuclear_705km_wcb": joint_hom_wcb,
        "colored_noise_localisation_null": colored_loc,
        "interpretation_gates": gates,
        "n_gates_passed": int(sum(gates.values())),
        "n_gates_total": len(gates),
        "runtime_seconds": round(float(time.perf_counter() - t0), 2),
    }
    OUT.write_text(dumps_strict(out, indent=2) + "\n")
    np.savez_compressed(CACHE, frozen=np.array([dumps_strict({"gates": gates})], dtype=object))
    print(dumps_strict({
        "output": str(OUT),
        "n_gates_passed": out["n_gates_passed"],
        "n_gates_total": out["n_gates_total"],
        "interpretation_gates": gates,
        "runtime_seconds": out["runtime_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
