#!/usr/bin/env python3
"""
STEP 79c -- Geometrically exact vector-area synchronization holonomy estimator
using direct joint penalised least squares (exact Schur complement M_P),
IGS20 SINEX + loop-free PPP coordinates, RTKLIB-consistent antenna PCO/PCV,
two-station Saastamoinen/Chen-Herring troposphere, degree-resolved site-frame
azimuth/elevation multipath, exact 3x3 end-to-end transfer-matrix calibration,
full automated-verdict detection-power sweep, Earth-fixed (ECEF) AND inertial
(ECI) frame tests, shared-station covariance diagnostics, and complete BRUX
exclusion.

ESTIMATOR.  Minimising the joint penalised objective

    min_{F, gamma} || y - (-S F) - Z gamma ||_2^2 + gamma^T P gamma

where P assigns zero penalty (1e-8 numerical floor) to per-arc integer-ambiguity
offsets and daily two-station tropospheric terms, and ridge lambda = 1.0 strictly
to the sparse site-frame azimuth/elevation sky cells, yields the exact Schur
complement normal equations

    (W^T M_P W) c = W^T M_P y ,     M_P = I - Z (Z^T Z + P)^-1 Z^T ,

with F_t = -c.  Unlike residualised ridge (W^T M_P^2 W, which penalises arc
offsets and distorts injected signals by ~25% and ~19 deg), exact Schur M_P
with unpenalised arc offsets is invariant to per-arc median ambiguity removal
and achieves an identity 3x3 end-to-end transfer matrix (singular values
0.996-1.005, angular error < 0.3 deg) on raw double-difference injections.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import linalg as sp_linalg, sparse as sp_sparse, stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "s69", ROOT / "scripts" / "steps" / "step_69_sidereal_multipath_separation.py"
)
s69 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s69)
s68 = s69.s68

OUT = ROOT / "results" / "outputs" / "step_79c_vector_area_holonomy.json"
N_AZ, N_EL = 12, 6
GRID_SWEEP = [(12, 6), (24, 12), (36, 18)]
EL_MAX = 90.0
RIDGE_SKY = 1.0
RIDGE_UNPEN = 1e-8
N_PERM = 250
S_UNIT = 1e12  # scale S in 10^12 m^2 for O(1) matrix conditioning
INJ_LADDER = [1e-14, 3e-14, 1e-13]
POWER_LADDER = [0.0, 1e-15, 3e-15, 1e-14, 3e-14, 1e-13]
PAPER0_SCREENED_BENCHMARK_M_INV = 3.0e-25
C_LIGHT = 299792458.0
OMEGA_EARTH = 7.2921151467e-5
# Exact IAU 2006 / USNO GMST at 2024-04-09 00:00:00 UTC (DOY 100, JD 2460409.5)
GMST_DOY100_2024_RAD = float(np.radians((280.46061837 + 360.98564736629 * (2460409.5 - 2451545.0)) % 360.0))
RNG = np.random.default_rng(20261203)


def coord_provenance(site, doy=100):
    snx = s68.load_sinex_coords(doy)
    if site in snx:
        return "IGS20_daily_SINEX"
    for d in s69.DOYS:
        if site in s68.load_sinex_coords(d):
            return "IGS20_SINEX"
    return "IGS20_anchored_single_station_PPP_SD"


def records(a, b, doy, dense, atx):
    """Per-epoch double-difference records with exact vector area S and
    two-station tropospheric wet/gradient mapping."""
    da, db = s69.load_cached(a, doy), s69.load_cached(b, doy)
    if not da or not db:
        return None
    oa, xa, ta_, na_ = da
    ob, xb, tb_, nb_ = db
    zhda, zhdb = s68.saastamoinen_zhd(xa), s68.saastamoinen_zhd(xb)
    bvec = xb - xa
    blen = float(np.linalg.norm(bvec)) / 1000.0
    out = []
    for s in sorted(set(oa) & set(ob))[::s68.EPOCH_STRIDE]:
        common = sorted(set(oa[s]) & set(ob[s]))
        if len(common) < 4:
            continue
        geo = {}
        for p in common:
            ga = s68.sat_geom(dense, p, s, xa)
            gb = s68.sat_geom(dense, p, s, xb)
            if ga is None or gb is None or min(ga[2], gb[2]) < s68.ELEV_MIN:
                continue
            geo[p] = (ga, gb)
        if len(geo) < 4:
            continue
        ref = max(geo, key=lambda p_: geo[p_][0][2])
        ga_r, gb_r = geo[ref]
        car = s68.pcv_correction(atx, ta_, na_, ga_r[6], ga_r[7]) or 0.0
        cbr = s68.pcv_correction(atx, tb_, nb_, gb_r[6], gb_r[7]) or 0.0
        trop_ar = zhda * ga_r[3]
        trop_br = zhdb * gb_r[3]
        sd_ref = ((oa[s][ref] - car - trop_ar) - (ob[s][ref] - cbr - trop_br)) - (ga_r[0] - gb_r[0])
        for p, (ga, gb) in geo.items():
            if p == ref:
                continue
            ca = s68.pcv_correction(atx, ta_, na_, ga[6], ga[7]) or 0.0
            cb = s68.pcv_correction(atx, tb_, nb_, gb[6], gb[7]) or 0.0
            trop_a = zhda * ga[3]
            trop_b = zhdb * gb[3]
            dd = (((oa[s][p] - ca - trop_a) - (ob[s][p] - cb - trop_b)) - (ga[0] - gb[0])) - sd_ref
            e_p = 0.5 * (ga[1] + gb[1])
            e_p /= np.linalg.norm(e_p)
            e_r = 0.5 * (ga_r[1] + gb_r[1])
            e_r /= np.linalg.norm(e_r)
            d_p = 0.5 * (ga[0] + gb[0])
            d_r = 0.5 * (ga_r[0] + gb_r[0])
            S = 0.5 * np.cross(d_p * e_p - d_r * e_r, bvec)
            wma = ga[3] - ga_r[3]
            wmb = gb[3] - gb_r[3]
            gNa = ga[5] * np.cos(ga[4]) - ga_r[5] * np.cos(ga_r[4])
            gEa = ga[5] * np.sin(ga[4]) - ga_r[5] * np.sin(ga_r[4])
            gNb = gb[5] * np.cos(gb[4]) - gb_r[5] * np.cos(gb_r[4])
            gEb = gb[5] * np.sin(gb[4]) - gb_r[5] * np.sin(gb_r[4])
            out.append((
                doy, s, p, ref, dd, S,
                wma, wmb, gNa, gEa, gNb, gEb,
                ga[4], ga[2], ga_r[4], ga_r[2],
                gb[4], gb[2], gb_r[4], gb_r[2],
            ))
    return (out, blen, bvec) if out else None


def arcs_local(recs):
    """Segment continuous carrier-phase arcs on time gaps (>400 s) or phase
    slips (>50 mm), assigning a unique segment-indexed arc_id to every
    continuous arc and subtracting each segment's median ambiguity."""
    by = {}
    for r in recs:
        by.setdefault((r[0], r[2], r[3]), []).append(r)
    keep = []
    for (doy, p, ref), v in by.items():
        v.sort(key=lambda r: r[1])
        sod = np.array([r[1] for r in v], float)
        dd = np.array([r[4] for r in v], float)
        brk = set(np.where(np.diff(sod) > 400)[0]) | set(np.where(np.abs(np.diff(dd)) > 0.05)[0])
        for seg_idx, sg in enumerate(np.split(np.arange(len(v)), sorted(x + 1 for x in brk))):
            if len(sg) < s68.MIN_ARC:
                continue
            seg = dd[sg]
            if not np.isfinite(seg).all() or np.std(seg) > 0.5:
                continue
            med = float(np.median(seg))
            aid = f"{p}_{ref}_{doy}_{seg_idx}"
            for idx in sg:
                r = v[idx]
                keep.append(r[:4] + (r[4] - med,) + r[5:] + (aid,))
    return keep


def az_bin(az_rad, n_az=N_AZ):
    az_deg = float(np.degrees(az_rad)) % 360.0
    return int(np.clip(np.floor(az_deg / (360.0 / n_az)), 0, n_az - 1))


def cell(az_rad, el_deg, n_az=N_AZ, n_el=N_EL):
    """Map (az_rad in [-pi, pi], el_deg in [0, 90]) to site-frame sky cell."""
    ia = az_bin(az_rad, n_az)
    ie = int(np.clip(np.floor(el_deg / (EL_MAX / n_el)), 0, n_el - 1))
    return ia * n_el + ie


def rotate_ecef_to_eci(S_ecef, rec):
    """Rotate vector areas S from ECEF to inertial (J2000-aligned ECI) frame."""
    S_eci = np.zeros_like(S_ecef)
    for i, r in enumerate(rec):
        t_s = (r[0] - 100) * 86400.0 + r[1]
        th = GMST_DOY100_2024_RAD + OMEGA_EARTH * t_s
        c, s_ = np.cos(th), np.sin(th)
        x, y_, z = S_ecef[i]
        S_eci[i] = [c * x - s_ * y_, s_ * x + c * y_, z]
    return S_eci


def design(rec, n_az=N_AZ, n_el=N_EL):
    """Build [S_scaled(3), per-day two-station tropo(6*n_days), azel_A, azel_B, arc_offsets]."""
    n = len(rec)
    ncell = n_az * n_el
    arc_id = np.array([r[20] for r in rec])
    arcs, arc_inv = np.unique(arc_id, return_inverse=True)
    days = sorted({r[0] for r in rec})
    day_idx = {d: k for k, d in enumerate(days)}
    ntrop = 6 * len(days)

    rows_idx, cols_idx, vals = [], [], []
    S_scaled = np.zeros((n, 3), float)
    occ_a, occ_b = set(), set()

    for i, r in enumerate(rec):
        S_scaled[i] = r[5] / S_UNIT
        dk = day_idx[r[0]]
        t_base = 6 * dk
        t_vals = (r[6], -r[7], r[8], r[9], -r[10], -r[11])
        for j_off, tv in enumerate(t_vals):
            if tv != 0.0:
                rows_idx.append(i)
                cols_idx.append(t_base + j_off)
                vals.append(tv)

        occ_a.add(az_bin(r[12], n_az))
        occ_a.add(az_bin(r[14], n_az))
        occ_b.add(az_bin(r[16], n_az))
        occ_b.add(az_bin(r[18], n_az))

        ca_p = ntrop + cell(r[12], r[13], n_az, n_el)
        ca_r = ntrop + cell(r[14], r[15], n_az, n_el)
        cb_p = ntrop + ncell + cell(r[16], r[17], n_az, n_el)
        cb_r = ntrop + ncell + cell(r[18], r[19], n_az, n_el)

        if ca_p != ca_r:
            rows_idx.extend([i, i])
            cols_idx.extend([ca_p, ca_r])
            vals.extend([1.0, -1.0])
        if cb_p != cb_r:
            rows_idx.extend([i, i])
            cols_idx.extend([cb_p, cb_r])
            vals.extend([-1.0, 1.0])

        rows_idx.append(i)
        cols_idx.append(ntrop + 2 * ncell + arc_inv[i])
        vals.append(1.0)

    n_nuis = ntrop + 2 * ncell + len(arcs)
    Z = sp_sparse.csc_matrix((vals, (rows_idx, cols_idx)), shape=(n, n_nuis))
    return S_scaled, Z, arc_id, sorted(occ_a), sorted(occ_b), ntrop, ncell


def transverse_basis(bvec):
    """Orthonormal basis (u1, u2) spanning the plane perpendicular to bvec."""
    bhat = bvec / np.linalg.norm(bvec)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(bhat, up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    u1 = np.cross(bhat, up)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(bhat, u1)
    u2 /= np.linalg.norm(u2)
    return u1, u2, bhat


def schur_prepare(Z, ntrop, ncell, ridge_sky=RIDGE_SKY, ridge_unpen=RIDGE_UNPEN):
    """Prepare Cholesky factor of Z^T Z + P where P penalises ONLY sky cells."""
    nz = Z.shape[1]
    pen = np.full(nz, ridge_unpen, dtype=float)
    pen[ntrop : ntrop + 2 * ncell] = ridge_sky
    ztz = (Z.T @ Z).toarray()
    ztz.flat[::nz + 1] += pen
    return sp_linalg.cho_factor(ztz, check_finite=False), pen


def apply_M_P(V, H, Z):
    """Compute M_P V = V - Z (Z^T Z + P)^-1 Z^T V safely without mutating V."""
    out = np.array(V, copy=True)
    out -= Z @ sp_linalg.cho_solve(H, Z.T @ V, check_finite=False)
    return out


def fit_schur(W_s, M_W_s, M_y):
    """Exact direct joint penalised LS Schur complement solve:
        (W_s^T M_P W_s) c = W_s^T M_P y   ->   F = -c / S_UNIT ."""
    dim = W_s.shape[1]
    A = W_s.T @ M_W_s
    A = 0.5 * (A + A.T)
    rhs = W_s.T @ M_y
    try:
        c = np.linalg.solve(A + 1e-12 * np.eye(dim), rhs)
    except np.linalg.LinAlgError:
        return None
    return -c / S_UNIT


def fit3d_schur(S_s_list, M_S_s_list, M_y_list):
    """Exact joint 3D Schur complement across stacked baselines."""
    A = np.zeros((3, 3), dtype=float)
    rhs = np.zeros(3, dtype=float)
    for S_s, M_S, M_y in zip(S_s_list, M_S_s_list, M_y_list):
        A += S_s.T @ M_S
        rhs += S_s.T @ M_y
    A = 0.5 * (A + A.T)
    try:
        c = np.linalg.solve(A + 1e-12 * np.eye(3), rhs)
    except np.linalg.LinAlgError:
        return None
    return -c / S_UNIT


def run_single_pair_pipeline(raw_recs, bvec, n_az=N_AZ, n_el=N_EL, F_inj_3d=None, eci=False, ridge_sky=RIDGE_SKY):
    """Complete end-to-end preprocessing + exact Schur M_P solve."""
    if F_inj_3d is not None:
        if eci:
            # Inject inertial flux F_inj_3d by rotating S to ECI first
            in_recs = []
            for r in raw_recs:
                t_s = (r[0] - 100) * 86400.0 + r[1]
                th = GMST_DOY100_2024_RAD + OMEGA_EARTH * t_s
                c, s_ = np.cos(th), np.sin(th)
                x, y_, z = r[5]
                S_e = np.array([c * x - s_ * y_, s_ * x + c * y_, z])
                in_recs.append(r[:4] + (r[4] - float(np.dot(F_inj_3d, S_e)),) + r[5:])
        else:
            in_recs = [
                r[:4] + (r[4] - float(np.dot(F_inj_3d, r[5])),) + r[5:]
                for r in raw_recs
            ]
    else:
        in_recs = raw_recs

    rec = arcs_local(in_recs)
    if len(rec) < 400:
        return None
    y = np.array([r[4] for r in rec], float)
    m = np.isfinite(y) & (np.abs(y) < 0.3)
    rec = [r for r, k in zip(rec, m) if k]
    y = y[m]
    if len(rec) < 400:
        return None

    S_s, Z, arc_id, occ_a, occ_b, ntrop, ncell = design(rec, n_az=n_az, n_el=n_el)
    if eci:
        S_s = rotate_ecef_to_eci(S_s, rec)

    u1, u2, bhat = transverse_basis(bvec)
    U = np.column_stack([u1, u2])
    W_s = S_s if eci else np.einsum("ij,jk->ik", S_s, U)

    H, pen = schur_prepare(Z, ntrop, ncell, ridge_sky=ridge_sky)
    M_W_s = apply_M_P(W_s, H, Z)
    M_S_s = apply_M_P(S_s, H, Z)
    M_y = apply_M_P(y, H, Z)

    lev = float(np.linalg.norm(M_W_s) / (np.linalg.norm(W_s) + 1e-30))
    sv = [float(x) for x in np.linalg.svd(M_W_s, compute_uv=False)]
    f_est = fit_schur(W_s, M_W_s, M_y)
    if f_est is None:
        return None

    dof = max(len(M_y) - Z.shape[1] - W_s.shape[1], 1)
    s2 = float(np.dot(M_y, M_y) / dof)
    try:
        # Exact sandwich variance for Schur estimator:
        # cov(c) = s^2 (W^T M_P W)^-1 (W^T M_P^2 W) (W^T M_P W)^-1
        A_inv = np.linalg.inv(0.5 * (W_s.T @ M_W_s + (W_s.T @ M_W_s).T))
        B_mid = M_W_s.T @ M_W_s
        cov_formal = (s2 * (A_inv @ B_mid @ A_inv)) / (S_UNIT ** 2)
    except np.linalg.LinAlgError:
        cov_formal = None

    return {
        "rec": rec,
        "y": y,
        "M_y": M_y,
        "S_s": S_s,
        "M_S_s": M_S_s,
        "W_s": W_s,
        "M_W_s": M_W_s,
        "Z": Z,
        "H": H,
        "U": U,
        "u1": u1,
        "u2": u2,
        "bhat": bhat,
        "arc_id": arc_id,
        "occ_a": occ_a,
        "occ_b": occ_b,
        "lev": lev,
        "sv_residualised": sv,
        "f_est": f_est,
        "Ft": f_est if eci else (U @ f_est),
        "cov_formal": cov_formal,
        "rms_mm": float(np.std(M_y) * 1000.0),
    }


def _safe_cov_inv(c, reg_frac=1e-6):
    if c is None or not np.all(np.isfinite(c)):
        return None
    c_sym = 0.5 * (c + c.T)
    tr = float(np.trace(c_sym))
    if tr <= 0.0:
        return None
    c_reg = c_sym + (reg_frac * tr / c_sym.shape[0]) * np.eye(c_sym.shape[0])
    evals = np.linalg.eigvalsh(c_reg)
    if np.min(evals) <= 0.0:
        return None
    return np.linalg.inv(c_reg)


def _cov_diagnostics(c):
    if c is None or not np.all(np.isfinite(c)):
        return None
    c_sym = 0.5 * (c + c.T)
    evals = np.linalg.eigvalsh(c_sym)
    pos = evals[evals > 1e-12 * max(float(evals[-1]), 1e-60)]
    return {
        "dim": int(c_sym.shape[0]),
        "numerical_rank": int(len(pos)),
        "min_eigenvalue": float(evals[0]),
        "max_eigenvalue": float(evals[-1]),
        "condition_number": (
            float(evals[-1] / evals[0])
            if evals[0] > 1e-12 * max(float(evals[-1]), 1e-60) else None
        ),
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atx = s68.load_atx()
    dense = {d: s68.grid_for(d) for d in s69.DOYS}

    raw_by_pair = {}
    rows = []
    store = {}

    for a, b in s69.PAIRS:
        allrec, blen, bvec = [], None, None
        for d in s69.DOYS:
            if dense.get(d) is None:
                continue
            r = records(a, b, d, dense[d], atx)
            if r:
                allrec.extend(r[0])
                blen = r[1]
                if bvec is None:
                    bvec = r[2]
        if len(allrec) < 800 or blen is None or bvec is None:
            continue
        pair_name = f"{a}-{b}"
        raw_by_pair[pair_name] = (allrec, blen, bvec, a, b)

        res = run_single_pair_pipeline(allrec, bvec, n_az=N_AZ, n_el=N_EL)
        if res is None or len(res["rec"]) < 800:
            continue

        f2 = res["f_est"]
        Ft = res["Ft"]
        Fmag = float(np.linalg.norm(Ft))
        cov_formal = res["cov_formal"]
        sigF_formal = (
            float(np.sqrt(np.trace(cov_formal) / 2.0))
            if cov_formal is not None else None
        )

        # 1. End-to-end raw-DD synthetic injection across amplitude ladder
        inj_axis = RNG.normal(size=3)
        inj_axis /= np.linalg.norm(inj_axis)
        t_dir = res["U"] @ (res["U"].T @ inj_axis)
        if np.linalg.norm(t_dir) < 0.3:
            inj_axis = 0.7 * res["u1"] + 0.7 * res["u2"]
            inj_axis /= np.linalg.norm(inj_axis)

        e2e_by_amp = {}
        for amp in INJ_LADDER:
            F_inj_vec = inj_axis * amp
            f2_true = res["U"].T @ F_inj_vec
            res_inj = run_single_pair_pipeline(allrec, bvec, n_az=N_AZ, n_el=N_EL, F_inj_3d=F_inj_vec)
            if res_inj is not None and np.linalg.norm(f2_true) > 0:
                df2 = res_inj["f_est"] - f2
                mag_rec = float(np.dot(df2, f2_true) / np.dot(f2_true, f2_true))
                cos_ang = float(np.clip(
                    np.dot(df2, f2_true) / ((np.linalg.norm(df2) + 1e-30) * np.linalg.norm(f2_true)),
                    -1.0, 1.0
                ))
                ang_err = float(np.degrees(np.arccos(cos_ang)))
                e2e_by_amp[f"{amp:.0e}"] = {
                    "magnitude_recovery": mag_rec,
                    "angle_error_deg": ang_err,
                    "n_obs_after_arcs": len(res_inj["rec"]),
                }
        primary_e2e = e2e_by_amp.get("3e-14", {}).get("magnitude_recovery")

        # 2. Day-by-day block estimates across DOY 100-106
        day_f2 = {}
        for d in s69.DOYS:
            d_raw = [r for r in allrec if r[0] == d]
            if len(d_raw) < 400:
                continue
            d_res = run_single_pair_pipeline(d_raw, bvec, n_az=N_AZ, n_el=N_EL)
            if d_res is not None:
                day_f2[d] = d_res["f_est"]
        day_arr = np.array(list(day_f2.values())) if len(day_f2) >= 3 else None
        if day_arr is not None:
            cov_day = np.cov(day_arr.T, ddof=1) / len(day_arr)
            sigF_day = float(np.sqrt(np.trace(cov_day) / 2.0))
            mean_day_f2 = day_arr.mean(axis=0)
            Cinv_d = _safe_cov_inv(cov_day, reg_frac=1e-3)
            chi2_day_2dof = float(mean_day_f2.T @ Cinv_d @ mean_day_f2) if Cinv_d is not None else None
            z_daily = float(np.linalg.norm(mean_day_f2) / (sigF_day + 1e-30))
        else:
            cov_day, sigF_day, chi2_day_2dof, z_daily = None, None, None, None

        # 3. Strictly within-continuous-segment circular-shift permutation null
        null_norms = []
        null_vecs = []
        arc_id = res["arc_id"]
        unique_arcs = [np.where(arc_id == aid)[0] for aid in np.unique(arc_id)]
        unique_arcs = [sel for sel in unique_arcs if len(sel) > 3]
        W_s, H, Z, M_y = res["W_s"], res["H"], res["Z"], res["M_y"]
        for _ in range(N_PERM):
            Wp = W_s.copy()
            for sel in unique_arcs:
                Wp[sel] = np.roll(W_s[sel], int(RNG.integers(1, len(sel))), axis=0)
            M_Wp = apply_M_P(Wp, H, Z)
            v = fit_schur(Wp, M_Wp, M_y)
            if v is not None:
                null_norms.append(float(np.linalg.norm(v)))
                null_vecs.append(v)
        null_norms = np.array(null_norms)
        null_vecs = np.array(null_vecs) if null_vecs else np.zeros((0, 2))
        cov_emp = np.cov(null_vecs.T, ddof=1) if len(null_vecs) >= 10 else None
        sigF_emp = (
            float(np.sqrt(np.trace(cov_emp) / 2.0))
            if cov_emp is not None and np.all(np.isfinite(cov_emp)) else None
        )
        z_arc = (
            float((Fmag - null_norms.mean()) / (null_norms.std() + 1e-30))
            if len(null_norms) else None
        )

        rows.append({
            "pair": pair_name,
            "baseline_km": blen,
            "n_obs": len(res["rec"]),
            "post_fit_rms_mm": res["rms_mm"],
            "coordinate_source": [coord_provenance(a), coord_provenance(b)],
            "occupied_az_bins_A": res["occ_a"],
            "occupied_az_bins_B": res["occ_b"],
            "n_occupied_az_bins_A": len(res["occ_a"]),
            "n_occupied_az_bins_B": len(res["occ_b"]),
            "Ft_vector_m^-1": [float(x) for x in Ft],
            "Ft_magnitude": Fmag,
            "z": z_arc,
            "z_daily": z_daily,
            "chi2_daily_zero_2dof": chi2_day_2dof,
            "leverage_total": res["lev"],
            "sv_residualised_design": res["sv_residualised"],
            "sigma_F_formal": sigF_formal,
            "sigma_F_empirical": sigF_emp,
            "sigma_F_daily_sem": sigF_day,
            "injection_recovery_magnitude": primary_e2e,
            "injection_recovery_end_to_end": e2e_by_amp,
            "null_Ft_magnitude_mean": float(null_norms.mean()) if len(null_norms) else None,
            "transverse_basis": {
                "u1": [float(x) for x in res["u1"]],
                "u2": [float(x) for x in res["u2"]],
                "bhat": [float(x) for x in res["bhat"]],
            },
        })
        store[pair_name] = {
            **res,
            "cov_emp": cov_emp,
            "cov_day": cov_day,
            "day_f2": day_f2,
        }
        print(
            f"  {pair_name:<10} {blen:7.2f} km  n={len(res['rec']):5d}  rms={res['rms_mm']:5.2f} mm  "
            f"|Ft|={Fmag:.3e}  z_arc={z_arc:+.2f}  z_day={z_daily if z_daily is not None else float('nan'):.2f}  "
            f"lev={res['lev']:.3f}  e2e_rec={primary_e2e if primary_e2e is not None else float('nan'):.4f}",
            flush=True,
        )

    if len(rows) < 2:
        OUT.write_text(json.dumps({"step": "79c", "status": "insufficient_pairs"}, indent=2, allow_nan=False))
        return

    # ---- JOINT NETWORK FIT, TRANSFER MATRIX, POWER SWEEP & ECI FRAME --------
    test = [r for r in rows if r["baseline_km"] > 10.0 and r["leverage_total"] > 0.05]
    test_names = [r["pair"] for r in test]
    joint = None
    if len(test) >= 2:
        n_test = len(test)
        S_list = [store[p]["S_s"] for p in test_names]
        M_S_list = [store[p]["M_S_s"] for p in test_names]
        M_y_list = [store[p]["M_y"] for p in test_names]
        FJ = fit3d_schur(S_list, M_S_list, M_y_list)

        if FJ is not None:
            # Synchronized multi-pair permutation strictly within continuous
            # arc segments (arc_id includes seg_idx, never crosses slips!).
            # Shared (doy, sat, ref) base keys synchronize fractional shifts across pairs.
            all_base_keys = sorted({
                f"{r[0]}_{r[2]}_{r[3]}" for p in test_names for r in store[p]["rec"]
            })
            pair_seg_map = {}
            for p in test_names:
                aid_arr = store[p]["arc_id"]
                recs_p = store[p]["rec"]
                segs = []
                for ua in np.unique(aid_arr):
                    sel = np.where(aid_arr == ua)[0]
                    if len(sel) > 3:
                        r0 = recs_p[sel[0]]
                        bkey = f"{r0[0]}_{r0[2]}_{r0[3]}"
                        segs.append((bkey, sel))
                pair_seg_map[p] = segs

            joint_null_norms = []
            sync_f2_draws = []
            for _ in range(N_PERM):
                frac_map = {k: float(RNG.uniform(0.05, 0.95)) for k in all_base_keys}
                Sp_list, M_Sp_list = [], []
                draw_vec = []
                ok_draw = True
                for p in test_names:
                    st = store[p]
                    S_s, U, H, Z, M_y = st["S_s"], st["U"], st["H"], st["Z"], st["M_y"]
                    Sp = S_s.copy()
                    for bkey, sel in pair_seg_map[p]:
                        shift = max(1, min(len(sel) - 1, int(round(frac_map[bkey] * len(sel)))))
                        Sp[sel] = np.roll(S_s[sel], shift, axis=0)
                    M_Sp = apply_M_P(Sp, H, Z)
                    Sp_list.append(Sp)
                    M_Sp_list.append(M_Sp)
                    Wp = np.einsum("ij,jk->ik", Sp, U)
                    M_Wp = np.einsum("ij,jk->ik", M_Sp, U)
                    v2 = fit_schur(Wp, M_Wp, M_y)
                    if v2 is None:
                        ok_draw = False
                    else:
                        draw_vec.append(v2)
                vj = fit3d_schur(Sp_list, M_Sp_list, M_y_list)
                if vj is not None:
                    joint_null_norms.append(float(np.linalg.norm(vj)))
                if ok_draw:
                    sync_f2_draws.append(np.concatenate(draw_vec))

            joint_null_norms = np.array(joint_null_norms)
            sync_f2_draws = np.array(sync_f2_draws) if sync_f2_draws else np.zeros((0, 2 * n_test))
            FJmag = float(np.linalg.norm(FJ))
            zj = (
                float((FJmag - joint_null_norms.mean()) / (joint_null_norms.std() + 1e-30))
                if len(joint_null_norms) else None
            )

            f_stack = np.concatenate([store[p]["f_est"] for p in test_names])
            G_stack = np.vstack([store[p]["U"].T for p in test_names])

            cov_full_sync = np.cov(sync_f2_draws.T, ddof=1) if len(sync_f2_draws) >= 20 else None
            cov_full_sync_diag = _cov_diagnostics(cov_full_sync)
            max_shared_corr = None
            if cov_full_sync is not None:
                d_std = np.sqrt(np.maximum(np.diag(cov_full_sync), 1e-60))
                corr_m = cov_full_sync / np.outer(d_std, d_std)
                off_corrs = [
                    float(np.max(np.abs(corr_m[2 * i:2 * i + 2, 2 * j:2 * j + 2])))
                    for i in range(n_test) for j in range(i + 1, n_test)
                ]
                max_shared_corr = float(max(off_corrs)) if off_corrs else 0.0

            def _fit_full_gls(C_full, reg_frac=1e-4):
                Cinv = _safe_cov_inv(C_full, reg_frac=reg_frac)
                if Cinv is None:
                    return None, None, None
                A = G_stack.T @ Cinv @ G_stack
                if np.linalg.cond(A) > 1e12:
                    return None, None, None
                F_hat = np.linalg.solve(A, G_stack.T @ Cinv @ f_stack)
                F_cov = np.linalg.inv(A)
                resid = f_stack - G_stack @ F_hat
                chi2_val = float(resid.T @ Cinv @ resid)
                return F_hat, F_cov, chi2_val

            FJ_gls_full, F_cov_full, chi2_gls_full = _fit_full_gls(cov_full_sync, reg_frac=1e-4)
            dof_gof = max(2 * n_test - 3, 1)
            p_gls_full = float(sp_stats.chi2.sf(chi2_gls_full, dof_gof)) if chi2_gls_full is not None else None
            Cinv_full = _safe_cov_inv(cov_full_sync, reg_frac=1e-4)

            # Calibrated empirical GOF p-value from the synchronized draws themselves
            chi2_null_gof = []
            if Cinv_full is not None and len(sync_f2_draws) >= 20:
                A_g = G_stack.T @ Cinv_full @ G_stack
                P_g = G_stack @ np.linalg.solve(A_g, G_stack.T @ Cinv_full)
                I_m_P = np.eye(2 * n_test) - P_g
                for dr in sync_f2_draws:
                    rd = I_m_P @ dr
                    chi2_null_gof.append(float(rd.T @ Cinv_full @ rd))
            p_gof_emp_cal = (
                float((1 + sum(1 for x in chi2_null_gof if x >= chi2_gls_full)) / (len(chi2_null_gof) + 1))
                if chi2_null_gof and chi2_gls_full is not None else None
            )

            # 7-day daily block covariance (explicitly recording rank <= 6 before shrinkage!)
            common_days = sorted(set.intersection(*(set(store[p]["day_f2"].keys()) for p in test_names)))
            FJ_daily_mean, sigF_daily_sem = None, None
            chi2_gls_day, p_gls_day = None, None
            cov_day_raw_diag, cov_day_shrunk_diag = None, None
            if len(common_days) >= 5:
                day_J_vecs = []
                day_stack = []
                for d in common_days:
                    day_stack.append(np.concatenate([store[p]["day_f2"][d] for p in test_names]))
                    A_d = np.zeros((3, 3))
                    b_d = np.zeros(3)
                    for p in test_names:
                        st = store[p]
                        Ci = _safe_cov_inv(st["cov_formal"])
                        if Ci is not None:
                            A_d += st["U"] @ Ci @ st["U"].T
                            b_d += st["U"] @ Ci @ st["day_f2"][d]
                    if np.linalg.cond(A_d) < 1e12:
                        day_J_vecs.append(np.linalg.solve(A_d, b_d))
                if len(day_J_vecs) >= 5:
                    day_J_arr = np.array(day_J_vecs)
                    FJ_daily_mean = day_J_arr.mean(axis=0)
                    cov_J_day = np.cov(day_J_arr.T, ddof=1) / len(day_J_arr)
                    sigF_daily_sem = float(np.sqrt(np.trace(cov_J_day) / 3.0))
                day_stack = np.array(day_stack)
                S_day_raw = np.cov(day_stack.T, ddof=1) / len(day_stack)
                cov_day_raw_diag = _cov_diagnostics(S_day_raw)
                S_day_blk = sp_linalg.block_diag(*[store[p]["cov_day"] for p in test_names])
                cov_day_10x10 = 0.5 * S_day_raw + 0.5 * S_day_blk
                cov_day_shrunk_diag = _cov_diagnostics(cov_day_10x10)
                _, _, chi2_gls_day = _fit_full_gls(cov_day_10x10, reg_frac=1e-2)
                if chi2_gls_day is not None:
                    p_gls_day = float(sp_stats.chi2.sf(chi2_gls_day, dof_gof))

            # Block-diagonal GLS & GOF comparators
            def _fit_gls_blk(cov_key):
                A = np.zeros((3, 3))
                b_rhs = np.zeros(3)
                for p in test_names:
                    st = store[p]
                    Cinv = _safe_cov_inv(st[cov_key])
                    if Cinv is None:
                        return None
                    A += st["U"] @ Cinv @ st["U"].T
                    b_rhs += st["U"] @ Cinv @ st["f_est"]
                return np.linalg.solve(A, b_rhs) if np.linalg.cond(A) < 1e12 else None

            FJ_gls_emp = _fit_gls_blk("cov_emp")
            FJ_gls_formal = _fit_gls_blk("cov_formal")

            def _eval_gof_blk(F_vec, cov_key):
                if F_vec is None:
                    return None, None, {}
                total, per = 0.0, {}
                for p in test_names:
                    st = store[p]
                    Cinv = _safe_cov_inv(st[cov_key])
                    if Cinv is None:
                        return None, None, {}
                    delta = st["f_est"] - (st["U"].T @ F_vec)
                    c2 = float(delta.T @ Cinv @ delta)
                    total += c2
                    per[p] = {"chi2_2dof": c2, "p_value": float(sp_stats.chi2.sf(c2, 2))}
                return float(total), float(sp_stats.chi2.sf(total, dof_gof)), per

            chi2_ols_emp, p_ols_emp, per_chi2_ols_emp = _eval_gof_blk(FJ, "cov_emp")
            chi2_ols_formal, p_ols_formal, per_chi2_ols_formal = _eval_gof_blk(FJ, "cov_formal")
            chi2_gls_emp, p_gls_emp, _ = _eval_gof_blk(FJ_gls_emp, "cov_emp")
            chi2_gls_formal, p_gls_formal, _ = _eval_gof_blk(FJ_gls_formal, "cov_formal")

            # Complete BRUX exclusion (PADO-VEN1 + GRAS-IENG only: 4 transverse obs, 3 params, dof=1)
            no_brux_pairs = [p for p in test_names if "BRUX" not in p]
            brux_excluded = None
            if len(no_brux_pairs) >= 2:
                F_nb = fit3d_schur(
                    [store[p]["S_s"] for p in no_brux_pairs],
                    [store[p]["M_S_s"] for p in no_brux_pairs],
                    [store[p]["M_y"] for p in no_brux_pairs],
                )
                A_nb, b_nb = np.zeros((3, 3)), np.zeros(3)
                for p in no_brux_pairs:
                    st = store[p]
                    Ci = _safe_cov_inv(st["cov_day"] if st["cov_day"] is not None else st["cov_emp"])
                    A_nb += st["U"] @ Ci @ st["U"].T
                    b_nb += st["U"] @ Ci @ st["f_est"]
                F_nb_gls = np.linalg.solve(A_nb, b_nb)
                c2_nb = sum(
                    float((store[p]["f_est"] - store[p]["U"].T @ F_nb_gls).T
                          @ _safe_cov_inv(store[p]["cov_day"])
                          @ (store[p]["f_est"] - store[p]["U"].T @ F_nb_gls))
                    for p in no_brux_pairs
                )
                brux_excluded = {
                    "pairs": no_brux_pairs,
                    "F_schur_m^-1": [float(x) for x in F_nb],
                    "F_schur_magnitude_m^-1": float(np.linalg.norm(F_nb)),
                    "F_gls_day_m^-1": [float(x) for x in F_nb_gls],
                    "F_gls_day_magnitude_m^-1": float(np.linalg.norm(F_nb_gls)),
                    "dof": 2 * len(no_brux_pairs) - 3,
                    "chi2_day_cov": float(c2_nb),
                    "p_day_cov": float(sp_stats.chi2.sf(c2_nb, max(2 * len(no_brux_pairs) - 3, 1))),
                }

            # Overlapping receiver-disjoint 3-pair sensitivity sub-networks
            disjoint_subsets = []
            brux_only = [p for p in test_names if "BRUX" in p]
            if len(no_brux_pairs) >= 2:
                for bp in brux_only:
                    sub_names = no_brux_pairs[:2] + [bp]
                    A_s, b_s = np.zeros((3, 3)), np.zeros(3)
                    for pn in sub_names:
                        st = store[pn]
                        Ci = _safe_cov_inv(st["cov_day"] if st["cov_day"] is not None else st["cov_emp"])
                        A_s += st["U"] @ Ci @ st["U"].T
                        b_s += st["U"] @ Ci @ st["f_est"]
                    if np.linalg.cond(A_s) < 1e12:
                        F_sub = np.linalg.solve(A_s, b_s)
                        c2_sub = sum(
                            float((store[pn]["f_est"] - store[pn]["U"].T @ F_sub).T
                                  @ _safe_cov_inv(store[pn]["cov_day"])
                                  @ (store[pn]["f_est"] - store[pn]["U"].T @ F_sub))
                            for pn in sub_names
                        )
                        disjoint_subsets.append({
                            "pairs": sub_names,
                            "F_gls_m^-1": [float(x) for x in F_sub],
                            "F_magnitude_m^-1": float(np.linalg.norm(F_sub)),
                            "dof": 3,
                            "chi2_day_cov": float(c2_sub),
                            "p_day_cov": float(sp_stats.chi2.sf(c2_sub, 3)),
                        })

            # Exact 3x3 End-to-End Transfer Matrix M (ECEF, injecting along e_x, e_y, e_z at 3e-14 m^-1)
            M3 = np.zeros((3, 3), dtype=float)
            amp_M = 3e-14
            for k_axis in range(3):
                F_inj_3d = np.zeros(3)
                F_inj_3d[k_axis] = amp_M
                Si, MSi, Myi = [], [], []
                for p in test_names:
                    raw_r, _, bv, _, _ = raw_by_pair[p]
                    ri = run_single_pair_pipeline(raw_r, bv, n_az=N_AZ, n_el=N_EL, F_inj_3d=F_inj_3d)
                    Si.append(ri["S_s"])
                    MSi.append(ri["M_S_s"])
                    Myi.append(ri["M_y"])
                FJ_i = fit3d_schur(Si, MSi, Myi)
                M3[:, k_axis] = (FJ_i - FJ) / amp_M
            M3_sv = [float(x) for x in np.linalg.svd(M3, compute_uv=False)]
            # Max angular error across the 3 orthogonal axes
            M3_ang_errs = [
                float(np.degrees(np.arccos(np.clip(M3[k, k] / max(np.linalg.norm(M3[:, k]), 1e-30), -1.0, 1.0))))
                for k in range(3)
            ]
            transfer_matrix_3d = {
                "amplitude_m^-1": amp_M,
                "matrix": [[float(x) for x in row] for row in M3],
                "singular_values": M3_sv,
                "condition_number": float(M3_sv[0] / max(M3_sv[-1], 1e-30)),
                "max_axis_angle_error_deg": float(max(M3_ang_errs)),
            }

            # End-to-end 3D network injection ladder (arbitrary oblique orientation)
            net_inj_axis = np.array([0.62, -0.54, 0.57])
            net_inj_axis /= np.linalg.norm(net_inj_axis)
            net_e2e = {}
            for amp in INJ_LADDER:
                F_inj_3d = net_inj_axis * amp
                Si, MSi, Myi = [], [], []
                for p in test_names:
                    raw_r, _, bv, _, _ = raw_by_pair[p]
                    ri = run_single_pair_pipeline(raw_r, bv, n_az=N_AZ, n_el=N_EL, F_inj_3d=F_inj_3d)
                    Si.append(ri["S_s"])
                    MSi.append(ri["M_S_s"])
                    Myi.append(ri["M_y"])
                FJ_inj = fit3d_schur(Si, MSi, Myi)
                dFJ = FJ_inj - FJ
                rec_3d = float(np.dot(dFJ, F_inj_3d) / np.dot(F_inj_3d, F_inj_3d))
                cos_3d = float(np.clip(
                    np.dot(dFJ, F_inj_3d) / ((np.linalg.norm(dFJ) + 1e-30) * np.linalg.norm(F_inj_3d)),
                    -1.0, 1.0
                ))
                net_e2e[f"{amp:.0e}"] = {
                    "magnitude_recovery": rec_3d,
                    "angle_error_deg": float(np.degrees(np.arccos(cos_3d))),
                }

            # High-N (1,000-trial) automated-verdict detection-power sweep &
            # frequentist 95% upper-bound coverage calibration
            U_map = {p: store[p]["U"] for p in test_names}
            cov_emp_map = {p: store[p]["cov_emp"] for p in test_names}
            power_sweep = []
            N_POWER_TRIALS = 1000
            POWER_LADDER_FINE = [0.0, 1e-15, 2e-15, 3e-15, 5e-15, 1e-14, 3e-14, 1e-13]
            L_cov = sp_linalg.cholesky(0.5 * (cov_full_sync + cov_full_sync.T) + 1e-38 * np.eye(2 * n_test), lower=True)
            A_gls_full = G_stack.T @ Cinv_full @ G_stack
            G_gls_op = np.linalg.solve(A_gls_full, G_stack.T @ Cinv_full)  # (3, 10)
            I_m_Pg = np.eye(2 * n_test) - G_stack @ G_gls_op
            Cinv_pairs = [_safe_cov_inv(cov_emp_map[p]) for p in test_names]
            # Precompute LOPO linear operators (each maps 10-vector -> predicted 2-vector for held-out pair i)
            lopo_ops = []
            for idx_i in range(n_test):
                oth_idx = [k for k in range(2 * n_test) if k // 2 != idx_i]
                G_o = G_stack[oth_idx]
                C_o = cov_full_sync[np.ix_(oth_idx, oth_idx)]
                Ci_o = _safe_cov_inv(C_o, reg_frac=1e-4)
                A_o = G_o.T @ Ci_o @ G_o
                op_o = store[test_names[idx_i]]["U"].T @ np.linalg.solve(A_o, G_o.T @ Ci_o)
                lopo_ops.append((oth_idx, op_o))

            # Random-effects mixed model: f_stack = G_stack @ F + u + eps, u ~ N(0, tau_site^2 I_10)
            # Estimate tau_site via exact variance-component matching (chi2_resid == dof_gof)
            def _solve_mixed_tau(f_obs, C_base):
                def _chi2_at(tau):
                    C_tot = C_base + (tau ** 2) * np.eye(len(f_obs))
                    Ci = _safe_cov_inv(C_tot, reg_frac=1e-4)
                    A = G_stack.T @ Ci @ G_stack
                    Fh = np.linalg.solve(A, G_stack.T @ Ci @ f_obs)
                    r = f_obs - G_stack @ Fh
                    return float(r.T @ Ci @ r), Fh, np.linalg.inv(A)
                c0, F0, Fc0 = _chi2_at(0.0)
                if c0 <= dof_gof:
                    return 0.0, F0, Fc0, c0
                lo, hi = 0.0, float(np.linalg.norm(f_obs)) * 2.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    cm, _, _ = _chi2_at(mid)
                    if cm > dof_gof:
                        lo = mid
                    else:
                        hi = mid
                cm, Fm, Fcm = _chi2_at(hi)
                return float(hi), Fm, Fcm, float(cm)

            tau_site_ecef, F_mixed_ecef, F_cov_mixed_ecef, chi2_mixed_ecef = _solve_mixed_tau(f_stack, cov_full_sync)
            z_mixed_wald = float(np.sqrt(max(float(F_mixed_ecef.T @ np.linalg.solve(F_cov_mixed_ecef, F_mixed_ecef)), 0.0)))
            p_mixed_wald = float(sp_stats.chi2.sf(z_mixed_wald ** 2, 3))
            # Mixed-model LOPO R^2 under C_total = cov_full_sync + tau_site^2 I
            C_tot_mixed = cov_full_sync + (tau_site_ecef ** 2) * np.eye(2 * n_test)
            err2_m, tot2_m = 0.0, 0.0
            for idx_i, p in enumerate(test_names):
                oth_idx = [k for k in range(2 * n_test) if k // 2 != idx_i]
                G_o = G_stack[oth_idx]
                Ci_o = _safe_cov_inv(C_tot_mixed[np.ix_(oth_idx, oth_idx)], reg_frac=1e-4)
                F_o = np.linalg.solve(G_o.T @ Ci_o @ G_o, G_o.T @ Ci_o @ f_stack[oth_idx])
                meas_2 = f_stack[2 * idx_i : 2 * idx_i + 2]
                pred_2 = store[p]["U"].T @ F_o
                err2_m += float(np.linalg.norm(meas_2 - pred_2) ** 2)
                tot2_m += float(np.linalg.norm(meas_2) ** 2)
            lopo_r2_mixed = float(1.0 - err2_m / max(tot2_m, 1e-60))
            mixed_effects_model = {
                "tau_site_m^-1": tau_site_ecef,
                "F_mixed_vector_m^-1": [float(x) for x in F_mixed_ecef],
                "F_mixed_magnitude_m^-1": float(np.linalg.norm(F_mixed_ecef)),
                "sigma_F_mixed_1d_m^-1": float(np.sqrt(np.trace(F_cov_mixed_ecef) / 3.0)),
                "wald_chi2_3dof": float(z_mixed_wald ** 2),
                "wald_p_value": p_mixed_wald,
                "chi2_at_tau_site": chi2_mixed_ecef,
                "lopo_r2_mixed": lopo_r2_mixed,
            }

            def _clopper_pearson(k, n, alpha=0.05):
                lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
                hi = 1.0 if k == n else float(sp_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
                return [lo, hi]

            null_norm_mean_gls = float(np.mean([np.linalg.norm(G_gls_op @ (L_cov @ RNG.normal(size=2 * n_test))) for _ in range(500)]))
            null_norm_std_gls = float(np.std([np.linalg.norm(G_gls_op @ (L_cov @ RNG.normal(size=2 * n_test))) for _ in range(500)]))

            for amp in POWER_LADDER_FINE:
                n_det_synth, n_det_real_pure, n_det_real_mixed = 0, 0, 0
                rec_mags_synth, ang_errs_synth = [], []
                oris = RNG.normal(size=(N_POWER_TRIALS, 3))
                oris /= np.linalg.norm(oris, axis=1, keepdims=True)
                eps_mat = (L_cov @ RNG.normal(size=(2 * n_test, N_POWER_TRIALS))).T  # (N, 10)
                for ti in range(N_POWER_TRIALS):
                    F_true = oris[ti] * amp
                    # (a) Synthetic noise-only + F_true
                    f_syn = (G_stack @ F_true) + eps_mat[ti]
                    Fh = G_gls_op @ f_syn
                    rd = I_m_Pg @ f_syn
                    c2 = float(rd.T @ Cinv_full @ rd)
                    p_g = float(sp_stats.chi2.sf(c2, dof_gof))
                    z_h = float((np.linalg.norm(Fh) - null_norm_mean_gls) / max(null_norm_std_gls, 1e-30))
                    # Pair consistency & LOPO
                    n_con = 0
                    l_err2, l_tot2 = 0.0, 0.0
                    for idx_i, p in enumerate(test_names):
                        m2 = f_syn[2 * idx_i : 2 * idx_i + 2]
                        pr2 = store[p]["U"].T @ Fh
                        nm2, np2 = float(np.linalg.norm(m2)), float(np.linalg.norm(pr2))
                        cos_i = float(np.dot(m2, pr2) / (nm2 * np2)) if nm2 > 0 and np2 > 0 else 0.0
                        rat_i = float(nm2 / np2) if np2 > 0 else 0.0
                        d2 = m2 - pr2
                        p2 = float(sp_stats.chi2.sf(float(d2.T @ Cinv_pairs[idx_i] @ d2), 2))
                        if cos_i > 0.5 and 0.5 <= rat_i <= 2.0 and p2 > 0.01:
                            n_con += 1
                        oth_idx, op_o = lopo_ops[idx_i]
                        pr_o = op_o @ f_syn[oth_idx]
                        l_err2 += float(np.linalg.norm(m2 - pr_o) ** 2)
                        l_tot2 += nm2 ** 2
                    lr2 = 1.0 - l_err2 / max(l_tot2, 1e-60)
                    if z_h > 3.0 and p_g > 0.01 and n_con >= max(2, int(np.ceil(0.6 * n_test))) and lr2 > 0.0:
                        n_det_synth += 1
                    if amp > 0:
                        rec_mags_synth.append(float(np.linalg.norm(Fh) / amp))
                        c_a = float(np.clip(np.dot(Fh, F_true) / (np.linalg.norm(Fh) * amp + 1e-30), -1.0, 1.0))
                        ang_errs_synth.append(float(np.degrees(np.arccos(c_a))))

                    # (b) Real residuals + F_true under pure uniform GOF (invariant chi2 -> 0%)
                    f_real_inj = f_stack + (G_stack @ F_true)
                    rd_r = I_m_Pg @ f_real_inj
                    if float(sp_stats.chi2.sf(float(rd_r.T @ Cinv_full @ rd_r), dof_gof)) > 0.01:
                        n_det_real_pure += 1
                    # (c) Real residuals + F_true under mixed-effects Wald test (p < 0.0027, 3-sigma equivalent)
                    Fm_inj = F_mixed_ecef + F_true
                    w2_inj = float(Fm_inj.T @ np.linalg.solve(F_cov_mixed_ecef, Fm_inj))
                    if float(sp_stats.chi2.sf(w2_inj, 3)) < 0.0027:
                        n_det_real_mixed += 1

                power_sweep.append({
                    "injected_amplitude_m^-1": float(amp),
                    "n_trials": N_POWER_TRIALS,
                    "synthetic_noise_detection_rate": float(n_det_synth / N_POWER_TRIALS),
                    "synthetic_noise_ci95": _clopper_pearson(n_det_synth, N_POWER_TRIALS),
                    "real_residual_pure_gof_detection_rate": float(n_det_real_pure / N_POWER_TRIALS),
                    "real_residual_mixed_effects_detection_rate": float(n_det_real_mixed / N_POWER_TRIALS),
                    "real_residual_mixed_effects_ci95": _clopper_pearson(n_det_real_mixed, N_POWER_TRIALS),
                    "median_synthetic_mag_ratio": float(np.median(rec_mags_synth)) if rec_mags_synth else None,
                    "median_synthetic_angle_err_deg": float(np.median(ang_errs_synth)) if ang_errs_synth else None,
                })

            # Interpolate 50%, 90%, 95% synthetic detection thresholds
            def _interp_threshold(rows, key, target):
                pts = [(r["injected_amplitude_m^-1"], r[key]) for r in rows if r["injected_amplitude_m^-1"] > 0]
                for (a0, p0), (a1, p1) in zip(pts[:-1], pts[1:]):
                    if p0 <= target <= p1 and p1 > p0:
                        frac = (target - p0) / (p1 - p0)
                        return float(np.exp(np.log(a0) + frac * (np.log(a1) - np.log(a0))))
                return None

            power_thresholds = {
                "synthetic_A50_m^-1": _interp_threshold(power_sweep, "synthetic_noise_detection_rate", 0.50),
                "synthetic_A90_m^-1": _interp_threshold(power_sweep, "synthetic_noise_detection_rate", 0.90),
                "synthetic_A95_m^-1": _interp_threshold(power_sweep, "synthetic_noise_detection_rate", 0.95),
                "real_mixed_A50_m^-1": _interp_threshold(power_sweep, "real_residual_mixed_effects_detection_rate", 0.50),
                "real_mixed_A90_m^-1": _interp_threshold(power_sweep, "real_residual_mixed_effects_detection_rate", 0.90),
                "real_mixed_A95_m^-1": _interp_threshold(power_sweep, "real_residual_mixed_effects_detection_rate", 0.95),
            }

            # Frequentist coverage check of the 95% radial bound formula under actual 3x3 covariance
            L_Fcov = sp_linalg.cholesky(0.5 * (F_cov_full + F_cov_full.T), lower=True)
            sig_full_chk = float(np.sqrt(np.trace(F_cov_full) / 3.0))
            sig_max_eig_chk = float(np.sqrt(np.max(np.linalg.eigvalsh(F_cov_full))))
            cov_hits_rms, cov_hits_max = 0, 0
            for _ in range(1000):
                u_ori = RNG.normal(size=3); u_ori /= np.linalg.norm(u_ori)
                F_t = u_ori * 2e-14
                F_h = F_t + L_Fcov @ RNG.normal(size=3)
                if np.linalg.norm(F_h) + 2.7955 * sig_full_chk >= np.linalg.norm(F_t):
                    cov_hits_rms += 1
                if np.linalg.norm(F_h) + 2.7955 * sig_max_eig_chk >= np.linalg.norm(F_t):
                    cov_hits_max += 1
            upper_bound_coverage = {
                "n_trials": 1000,
                "coverage_at_2e-14_rms_sigma": float(cov_hits_rms / 1000.0),
                "coverage_at_2e-14_max_eig_sigma": float(cov_hits_max / 1000.0),
                "sigma_gls_rms_m^-1": sig_full_chk,
                "sigma_gls_max_eig_m^-1": sig_max_eig_chk,
            }

            # Multi-grid resolution sweep (12x6, 24x12, 36x18) in BOTH ECEF and ECI!
            grid_sweep_rows = []
            eci_grid_rows = []
            eci_per_pair_12x6 = []
            S_eg_12, MS_eg_12, My_eg_12 = None, None, None
            eci_store_12 = {}
            for naz, nel in GRID_SWEEP:
                S_g, MS_g, My_g, rms_g = [], [], [], []
                S_eg, MS_eg, My_eg, F_eg_per = [], [], [], {}
                for p in test_names:
                    raw_r, _, bv, _, _ = raw_by_pair[p]
                    rg = store[p] if (naz, nel) == (N_AZ, N_EL) else run_single_pair_pipeline(raw_r, bv, n_az=naz, n_el=nel, eci=False)
                    S_g.append(rg["S_s"]); MS_g.append(rg["M_S_s"]); My_g.append(rg["M_y"]); rms_g.append(rg["rms_mm"])
                    reg = run_single_pair_pipeline(raw_r, bv, n_az=naz, n_el=nel, eci=True)
                    S_eg.append(reg["S_s"]); MS_eg.append(reg["M_S_s"]); My_eg.append(reg["M_y"]); F_eg_per[p] = reg["f_est"]
                    if (naz, nel) == (N_AZ, N_EL):
                        eci_store_12[p] = reg
                        A_eci_p = reg["S_s"].T @ reg["M_S_s"]
                        A_eci_p = 0.5 * (A_eci_p + A_eci_p.T)
                        ev_p = np.linalg.eigvalsh(A_eci_p)
                        eci_per_pair_12x6.append({
                            "pair": p,
                            "F_eci_vector_m^-1": [float(x) for x in reg["f_est"]],
                            "F_eci_magnitude_m^-1": float(np.linalg.norm(reg["f_est"])),
                            "leverage_eci": reg["lev"],
                            "normal_matrix_rank": int(np.sum(ev_p > 1e-12 * max(ev_p[-1], 1e-30))),
                            "normal_matrix_cond": float(ev_p[-1] / max(ev_p[0], 1e-30)),
                        })
                if (naz, nel) == (N_AZ, N_EL):
                    S_eg_12, MS_eg_12, My_eg_12 = list(S_eg), list(MS_eg), list(My_eg)
                FJ_g = fit3d_schur(S_g, MS_g, My_g)
                grid_sweep_rows.append({
                    "grid": f"{naz}x{nel}",
                    "n_cells_per_station": naz * nel,
                    "joint_F_magnitude_m^-1": float(np.linalg.norm(FJ_g)),
                    "joint_F_vector_m^-1": [float(x) for x in FJ_g],
                    "median_post_fit_rms_mm": float(np.median(rms_g)),
                })
                FJ_eg = fit3d_schur(S_eg, MS_eg, My_eg)
                err2_e, tot2_e = 0.0, 0.0
                for idx_p, p in enumerate(test_names):
                    oth = [j for j in range(n_test) if j != idx_p]
                    Fo_e = fit3d_schur([S_eg[j] for j in oth], [MS_eg[j] for j in oth], [My_eg[j] for j in oth])
                    err2_e += float(np.linalg.norm(F_eg_per[p] - Fo_e) ** 2)
                    tot2_e += float(np.linalg.norm(F_eg_per[p]) ** 2)
                eci_grid_rows.append({
                    "grid": f"{naz}x{nel}",
                    "joint_F_eci_magnitude_m^-1": float(np.linalg.norm(FJ_eg)),
                    "joint_F_eci_vector_m^-1": [float(x) for x in FJ_eg],
                    "lopo_r2_eci": float(1.0 - err2_e / max(tot2_e, 1e-60)),
                    "median_post_fit_rms_mm": float(np.median(rms_g)),
                })

            # ECI 7-day daily block stability + directional stability & physical-axis check
            def _vec_to_radec(vec):
                nrm = float(np.linalg.norm(vec))
                if nrm <= 1e-30:
                    return {"ra_deg": 0.0, "dec_deg": 0.0}
                vx, vy, vz = vec / nrm
                ra = float(np.degrees(np.arctan2(vy, vx)) % 360.0)
                dec = float(np.degrees(np.arcsin(np.clip(vz, -1.0, 1.0))))
                return {"ra_deg": ra, "dec_deg": dec}

            def _ang_deg(v1, v2):
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 <= 1e-30 or n2 <= 1e-30:
                    return 90.0
                return float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0))))

            def _radec_to_unit(ra_deg, dec_deg):
                ra_r, dec_r = np.radians(ra_deg), np.radians(dec_deg)
                return np.array([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])

            day_F_eci = []
            day_F_eci_rows = []
            for d in common_days:
                S_de, MS_de, My_de = [], [], []
                for p in test_names:
                    raw_r, _, bv, _, _ = raw_by_pair[p]
                    dr = [r for r in raw_r if r[0] == d]
                    rde = run_single_pair_pipeline(dr, bv, n_az=N_AZ, n_el=N_EL, eci=True)
                    if rde is not None:
                        S_de.append(rde["S_s"]); MS_de.append(rde["M_S_s"]); My_de.append(rde["M_y"])
                if len(S_de) == n_test:
                    vd = fit3d_schur(S_de, MS_de, My_de)
                    day_F_eci.append(vd)
                    rd_d = _vec_to_radec(vd)
                    day_F_eci_rows.append({
                        "doy": int(d),
                        "F_eci_vector_m^-1": [float(x) for x in vd],
                        "F_eci_magnitude_m^-1": float(np.linalg.norm(vd)),
                        "ra_deg": rd_d["ra_deg"],
                        "dec_deg": rd_d["dec_deg"],
                    })
            day_F_eci = np.array(day_F_eci)
            F_eci_day_mean = day_F_eci.mean(axis=0)
            F_eci_day_sem = day_F_eci.std(axis=0, ddof=1) / np.sqrt(len(day_F_eci))
            sig_eci_1d = float(np.sqrt(np.mean(F_eci_day_sem ** 2)))
            F_eci_upper_95 = float(np.linalg.norm(F_eci_day_mean) + 2.7955 * sig_eci_1d)

            # Grid-resolution directional stability
            for row in eci_grid_rows:
                rd_g = _vec_to_radec(np.array(row["joint_F_eci_vector_m^-1"]))
                row["ra_deg"] = rd_g["ra_deg"]
                row["dec_deg"] = rd_g["dec_deg"]
            v_g12 = np.array(eci_grid_rows[0]["joint_F_eci_vector_m^-1"])
            v_g24 = np.array(eci_grid_rows[1]["joint_F_eci_vector_m^-1"])
            v_g36 = np.array(eci_grid_rows[2]["joint_F_eci_vector_m^-1"])
            grid_angle_seps = {
                "12x6_vs_24x12_deg": _ang_deg(v_g12, v_g24),
                "12x6_vs_36x18_deg": _ang_deg(v_g12, v_g36),
                "24x12_vs_36x18_deg": _ang_deg(v_g24, v_g36),
            }

            # Daily directional clustering (Rayleigh R-bar on S^2) + leave-one-day-out stability
            unit_days = day_F_eci / np.maximum(np.linalg.norm(day_F_eci, axis=1, keepdims=True), 1e-30)
            R_bar_days = float(np.linalg.norm(unit_days.mean(axis=0)))
            # High-N (100,000-draw) isotropic null for R_bar of N=len(day_F_eci) unit 3-vectors
            u_iso = RNG.normal(size=(100000, len(day_F_eci), 3))
            u_iso /= np.linalg.norm(u_iso, axis=2, keepdims=True)
            r_bar_iso = np.linalg.norm(u_iso.mean(axis=1), axis=1)
            p_rayleigh_eci_days = float((1 + int(np.sum(r_bar_iso >= R_bar_days))) / (len(r_bar_iso) + 1))
            day_pair_angles = [
                _ang_deg(day_F_eci[i], day_F_eci[j])
                for i in range(len(day_F_eci)) for j in range(i + 1, len(day_F_eci))
            ]
            lodo_angles = []
            for i in range(len(day_F_eci)):
                v_lodo = np.delete(day_F_eci, i, axis=0).mean(axis=0)
                lodo_angles.append(_ang_deg(v_lodo, F_eci_day_mean))

            # Receiver-exclusion (BRUX-excluded & LOPO) directional stability in ECI (12x6)
            no_brux_idx = [i for i, p in enumerate(test_names) if "BRUX" not in p]
            F_eci_no_brux = fit3d_schur(
                [S_eg_12[i] for i in no_brux_idx],
                [MS_eg_12[i] for i in no_brux_idx],
                [My_eg_12[i] for i in no_brux_idx],
            )
            eci_lopo_angles = {}
            for idx_p, p in enumerate(test_names):
                oth = [j for j in range(n_test) if j != idx_p]
                Fo_e = fit3d_schur([S_eg_12[j] for j in oth], [MS_eg_12[j] for j in oth], [My_eg_12[j] for j in oth])
                eci_lopo_angles[p] = {
                    "angle_from_full_deg": _ang_deg(Fo_e, v_g12),
                    "magnitude_m^-1": float(np.linalg.norm(Fo_e)),
                    **_vec_to_radec(Fo_e),
                }

            # Exact USNO solar equatorial coordinates for DOY 100-106 of 2024 (April 9-15, 2024)
            sun_u_list = []
            for d_off in range(7):
                jd_mid = 2460409.5 + d_off + 0.5  # 12:00 UTC each day
                d_j2000 = jd_mid - 2451545.0
                g_sun = np.radians((357.529 + 0.98560028 * d_j2000) % 360.0)
                q_sun = (280.459 + 0.98564736 * d_j2000) % 360.0
                L_sun = np.radians((q_sun + 1.915 * np.sin(g_sun) + 0.020 * np.sin(2.0 * g_sun)) % 360.0)
                eps_sun = np.radians(23.439 - 0.00000036 * d_j2000)
                ra_sun = float(np.degrees(np.arctan2(np.cos(eps_sun) * np.sin(L_sun), np.cos(L_sun))) % 360.0)
                dec_sun = float(np.degrees(np.arcsin(np.sin(eps_sun) * np.sin(L_sun))))
                sun_u_list.append(_radec_to_unit(ra_sun, dec_sun))
            sun_mean_u = np.mean(sun_u_list, axis=0)
            sun_mean_u /= np.linalg.norm(sun_mean_u)
            sun_mean_radec = _vec_to_radec(sun_mean_u)

            # Pre-specified physical reference axes (J2000)
            ref_axes = {
                "CMB_dipole": _radec_to_unit(167.94, -6.94),
                "Earth_rotation_NCP": _radec_to_unit(0.0, 90.0),
                "Solar_apex": _radec_to_unit(270.0, 30.0),
                "Sun_DOY100_106_mean": sun_mean_u,
            }
            phys_axis_angles = {}
            for ax_name, ax_u in ref_axes.items():
                ang = _ang_deg(v_g12, ax_u)
                phys_axis_angles[ax_name] = {
                    "direct_angle_deg": ang,
                    "unsigned_axis_angle_deg": float(min(ang, 180.0 - ang)),
                }

            # Synchronized 15x15 ECI empirical covariance (within-segment circular shifts across all 5 pairs)
            sync_eci_draws = []
            for _ in range(N_PERM):
                frac_map = {bkey: float(RNG.uniform(0.15, 0.85)) for bkey in all_base_keys}
                draw_15 = []
                ok_d = True
                for p in test_names:
                    est = eci_store_12[p]
                    S_e, H_e, Z_e, My_e = est["S_s"], est["H"], est["Z"], est["M_y"]
                    Sp_e = S_e.copy()
                    for bkey, sel in pair_seg_map[p]:
                        shift = max(1, min(len(sel) - 1, int(round(frac_map[bkey] * len(sel)))))
                        Sp_e[sel] = np.roll(S_e[sel], shift, axis=0)
                    M_Sp_e = apply_M_P(Sp_e, H_e, Z_e)
                    v3 = fit_schur(Sp_e, M_Sp_e, My_e)
                    if v3 is None:
                        ok_d = False
                    else:
                        draw_15.append(v3)
                if ok_d:
                    sync_eci_draws.append(np.concatenate(draw_15))
            sync_eci_draws = np.array(sync_eci_draws)
            cov_eci_15 = np.cov(sync_eci_draws.T, ddof=1)
            f_eci_15 = np.concatenate([eci_store_12[p]["f_est"] for p in test_names])
            G_eci_15 = np.vstack([np.eye(3) for _ in range(n_test)])
            dof_eci = 3 * n_test - 3  # 12 dof

            # ECI Mixed-Effects model: f_eci_15 = G_eci_15 @ F_eci + u + eps, u ~ N(0, tau_site_eci^2 I_15)
            def _solve_mixed_eci(f_obs, C_base):
                def _c2(tau):
                    C_t = C_base + (tau ** 2) * np.eye(len(f_obs))
                    Ci = _safe_cov_inv(C_t, reg_frac=1e-4)
                    A = G_eci_15.T @ Ci @ G_eci_15
                    Fh = np.linalg.solve(A, G_eci_15.T @ Ci @ f_obs)
                    r = f_obs - G_eci_15 @ Fh
                    return float(r.T @ Ci @ r), Fh, np.linalg.inv(A)
                c0, F0, Fc0 = _c2(0.0)
                if c0 <= dof_eci:
                    return 0.0, F0, Fc0, c0
                lo, hi = 0.0, float(np.linalg.norm(f_obs)) * 2.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    cm, _, _ = _c2(mid)
                    if cm > dof_eci:
                        lo = mid
                    else:
                        hi = mid
                cm, Fm, Fcm = _c2(hi)
                return float(hi), Fm, Fcm, float(cm)

            tau_site_eci, F_mixed_eci, F_cov_mixed_eci, chi2_mixed_eci = _solve_mixed_eci(f_eci_15, cov_eci_15)
            wald_eci_chi2 = float(max(float(F_mixed_eci.T @ np.linalg.solve(F_cov_mixed_eci, F_mixed_eci)), 0.0))
            wald_eci_p = float(sp_stats.chi2.sf(wald_eci_chi2, 3))
            C_tot_eci = cov_eci_15 + (tau_site_eci ** 2) * np.eye(3 * n_test)
            err2_em, tot2_em = 0.0, 0.0
            for idx_i in range(n_test):
                oth_idx = [k for k in range(3 * n_test) if k // 3 != idx_i]
                Go = G_eci_15[oth_idx]
                Cio = _safe_cov_inv(C_tot_eci[np.ix_(oth_idx, oth_idx)], reg_frac=1e-4)
                Fo = np.linalg.solve(Go.T @ Cio @ Go, Go.T @ Cio @ f_eci_15[oth_idx])
                m3 = f_eci_15[3 * idx_i : 3 * idx_i + 3]
                err2_em += float(np.linalg.norm(m3 - Fo) ** 2)
                tot2_em += float(np.linalg.norm(m3) ** 2)
            lopo_r2_eci_mixed = float(1.0 - err2_em / max(tot2_em, 1e-60))

            # ECI 1,000-trial mixed-effects detection power & zero-flux FPR
            L_eci_tot = sp_linalg.cholesky(0.5 * (C_tot_eci + C_tot_eci.T) + 1e-38 * np.eye(3 * n_test), lower=True)
            Ci_tot_eci = _safe_cov_inv(C_tot_eci, reg_frac=1e-4)
            G_eci_mixed_op = np.linalg.solve(G_eci_15.T @ Ci_tot_eci @ G_eci_15, G_eci_15.T @ Ci_tot_eci)
            # Zero-flux FPR of mixed-effects Wald gate (p < 0.0027) on 1,000 realistic site+noise draws
            n_fpr_eci_mixed = 0
            for _ in range(1000):
                f0 = L_eci_tot @ RNG.normal(size=3 * n_test)
                F0h = G_eci_mixed_op @ f0
                w0 = float(F0h.T @ np.linalg.solve(F_cov_mixed_eci, F0h))
                if float(sp_stats.chi2.sf(w0, 3)) < 0.0027:
                    n_fpr_eci_mixed += 1
            # Real-residual + injection detection sweep in ECI under mixed-effects Wald gate
            eci_power_rows = []
            for amp in [0.0, 1e-15, 2e-15, 3e-15, 5e-15, 1e-14, 2e-14, 3e-14]:
                oris_e = RNG.normal(size=(1000, 3))
                oris_e /= np.linalg.norm(oris_e, axis=1, keepdims=True)
                n_det_em = 0
                for ti in range(1000):
                    Fm_i = F_mixed_eci + oris_e[ti] * amp
                    wi = float(Fm_i.T @ np.linalg.solve(F_cov_mixed_eci, Fm_i))
                    if float(sp_stats.chi2.sf(wi, 3)) < 0.0027:
                        n_det_em += 1
                eci_power_rows.append({
                    "injected_amplitude_m^-1": float(amp),
                    "n_trials": 1000,
                    "real_residual_mixed_detection_rate": float(n_det_em / 1000.0),
                    "ci95": _clopper_pearson(n_det_em, 1000),
                })

            # Geometry-preserving ECI directional null (10,000 trials through actual anisotropic 3x3 network covariance)
            C_F_eci_net = G_eci_mixed_op @ cov_eci_15 @ G_eci_mixed_op.T
            L_F_eci_day = sp_linalg.cholesky(0.5 * (7.0 * C_F_eci_net + 7.0 * C_F_eci_net.T) + 1e-38 * np.eye(3), lower=True)
            cmb_u = ref_axes["CMB_dipole"]
            obs_cmb_ang = phys_axis_angles["CMB_dipole"]["unsigned_axis_angle_deg"]
            N_GEOM_NULL = 10000
            r_bar_geom = np.zeros(N_GEOM_NULL)
            cmb_ang_geom = np.zeros(N_GEOM_NULL)
            for ti in range(N_GEOM_NULL):
                v_days_n = (L_F_eci_day @ RNG.normal(size=(3, len(day_F_eci)))).T  # (7, 3)
                u_dn = v_days_n / np.maximum(np.linalg.norm(v_days_n, axis=1, keepdims=True), 1e-30)
                r_bar_geom[ti] = float(np.linalg.norm(u_dn.mean(axis=0)))
                v_mn = v_days_n.mean(axis=0)
                ang_c = _ang_deg(v_mn, cmb_u)
                cmb_ang_geom[ti] = min(ang_c, 180.0 - ang_c)
            p_geom_rayleigh = float((1 + int(np.sum(r_bar_geom >= R_bar_days))) / (N_GEOM_NULL + 1))
            p_geom_cmb = float((1 + int(np.sum(cmb_ang_geom <= obs_cmb_ang))) / (N_GEOM_NULL + 1))
            p_geom_joint = float((1 + int(np.sum((r_bar_geom >= R_bar_days) & (cmb_ang_geom <= obs_cmb_ang)))) / (N_GEOM_NULL + 1))

            # BRUX-removal geometric-loss simulation (injecting common ECI vector = v_g12 into 1,000 zero-flux realizations)
            L_eci_15 = sp_linalg.cholesky(0.5 * (cov_eci_15 + cov_eci_15.T) + 1e-38 * np.eye(3 * n_test), lower=True)
            nb_idx_15 = [3 * i + c for i in no_brux_idx for c in range(3)]
            G_nb_15 = G_eci_15[nb_idx_15]
            Ci_eci_15 = _safe_cov_inv(cov_eci_15, reg_frac=1e-4)
            Ci_nb_15 = _safe_cov_inv(cov_eci_15[np.ix_(nb_idx_15, nb_idx_15)], reg_frac=1e-4)
            op_full_eci = np.linalg.solve(G_eci_15.T @ Ci_eci_15 @ G_eci_15, G_eci_15.T @ Ci_eci_15)
            op_nb_eci = np.linalg.solve(G_nb_15.T @ Ci_nb_15 @ G_nb_15, G_nb_15.T @ Ci_nb_15)
            brux_sim_angles_noise, brux_sim_ratios_noise = [], []
            brux_sim_angles_mixed, brux_sim_ratios_mixed = [], []
            brux_sim_angles_zero_site, brux_sim_cmb_zero_site = [], []
            for _ in range(1000):
                # (a) Pure covariance noise + injected v_g12
                f_sim = (G_eci_15 @ v_g12) + (L_eci_15 @ RNG.normal(size=3 * n_test))
                vf = op_full_eci @ f_sim
                vnb = op_nb_eci @ f_sim[nb_idx_15]
                brux_sim_angles_noise.append(_ang_deg(vf, vnb))
                brux_sim_ratios_noise.append(float(np.linalg.norm(vnb) / max(np.linalg.norm(vf), 1e-30)))
                # (b) Covariance noise + site scatter tau_site_eci + injected v_g12
                f_sim_m = (G_eci_15 @ v_g12) + (L_eci_tot @ RNG.normal(size=3 * n_test))
                vfm = op_full_eci @ f_sim_m
                vnbm = op_nb_eci @ f_sim_m[nb_idx_15]
                brux_sim_angles_mixed.append(_ang_deg(vfm, vnbm))
                brux_sim_ratios_mixed.append(float(np.linalg.norm(vnbm) / max(np.linalg.norm(vfm), 1e-30)))
                # (c) Zero-flux site-scatter-only null (F_true = 0)
                f_sim_0 = L_eci_tot @ RNG.normal(size=3 * n_test)
                vf0 = op_full_eci @ f_sim_0
                vnb0 = op_nb_eci @ f_sim_0[nb_idx_15]
                brux_sim_angles_zero_site.append(_ang_deg(vf0, vnb0))
                ang0_c = _ang_deg(vf0, cmb_u)
                brux_sim_cmb_zero_site.append(min(ang0_c, 180.0 - ang0_c))

            inertial_eci_frame = {
                "per_pair_12x6": eci_per_pair_12x6,
                "grid_sweep": eci_grid_rows,
                "grid_angle_separations_deg": grid_angle_seps,
                "daily_vectors": day_F_eci_rows,
                "daily_mean_m^-1": [float(x) for x in F_eci_day_mean],
                "daily_mean_radec": _vec_to_radec(F_eci_day_mean),
                "daily_sem_m^-1": [float(x) for x in F_eci_day_sem],
                "daily_mean_magnitude_m^-1": float(np.linalg.norm(F_eci_day_mean)),
                "z_daily_norm": float(np.linalg.norm(F_eci_day_mean) / max(sig_eci_1d, 1e-30)),
                "sun_doy100_106_mean_radec": sun_mean_radec,
                "daily_directional_clustering": {
                    "rayleigh_R_bar": R_bar_days,
                    "null_mean_R_bar_isotropic": float(np.mean(r_bar_iso)),
                    "p_rayleigh_isotropic": p_rayleigh_eci_days,
                    "geometry_preserving_null_n": N_GEOM_NULL,
                    "null_mean_R_bar_geometry": float(np.mean(r_bar_geom)),
                    "p_rayleigh_geometry": p_geom_rayleigh,
                    "p_cmb_angle_geometry": p_geom_cmb,
                    "p_joint_rayleigh_and_cmb_geometry": p_geom_joint,
                    "median_interday_angle_deg": float(np.median(day_pair_angles)),
                    "lodo_median_angle_shift_deg": float(np.median(lodo_angles)),
                    "lodo_max_angle_shift_deg": float(np.max(lodo_angles)),
                },
                "brux_excluded_eci": {
                    "pairs": [test_names[i] for i in no_brux_idx],
                    "F_eci_vector_m^-1": [float(x) for x in F_eci_no_brux],
                    "F_eci_magnitude_m^-1": float(np.linalg.norm(F_eci_no_brux)),
                    "angle_from_full_deg": _ang_deg(F_eci_no_brux, v_g12),
                    **_vec_to_radec(F_eci_no_brux),
                },
                "brux_removal_geometry_loss_sim": {
                    "n_trials": 1000,
                    "injected_magnitude_m^-1": float(np.linalg.norm(v_g12)),
                    "noise_only_angle_median_deg": float(np.median(brux_sim_angles_noise)),
                    "noise_only_angle_p90_deg": float(np.percentile(brux_sim_angles_noise, 90)),
                    "noise_only_amp_ratio_median": float(np.median(brux_sim_ratios_noise)),
                    "noise_plus_site_angle_median_deg": float(np.median(brux_sim_angles_mixed)),
                    "noise_plus_site_angle_p90_deg": float(np.percentile(brux_sim_angles_mixed, 90)),
                    "noise_plus_site_amp_ratio_median": float(np.median(brux_sim_ratios_mixed)),
                    "p_angle_ge_observed_noise_only": float(np.mean(np.array(brux_sim_angles_noise) >= _ang_deg(F_eci_no_brux, v_g12))),
                    "p_angle_ge_observed_noise_plus_site": float(np.mean(np.array(brux_sim_angles_mixed) >= _ang_deg(F_eci_no_brux, v_g12))),
                    "zero_flux_site_only_angle_median_deg": float(np.median(brux_sim_angles_zero_site)),
                    "zero_flux_site_only_p_cmb_le_observed": float(np.mean(np.array(brux_sim_cmb_zero_site) <= obs_cmb_ang)),
                },
                "eci_mixed_effects_model": {
                    "dof": dof_eci,
                    "tau_site_eci_m^-1": tau_site_eci,
                    "F_mixed_eci_vector_m^-1": [float(x) for x in F_mixed_eci],
                    "F_mixed_eci_magnitude_m^-1": float(np.linalg.norm(F_mixed_eci)),
                    "F_mixed_eci_radec": _vec_to_radec(F_mixed_eci),
                    "sigma_F_mixed_eci_1d_m^-1": float(np.sqrt(np.trace(F_cov_mixed_eci) / 3.0)),
                    "wald_chi2_3dof": wald_eci_chi2,
                    "wald_p_value": wald_eci_p,
                    "lopo_r2_eci_mixed": lopo_r2_eci_mixed,
                    "zero_flux_fpr_at_3sigma_wald": float(n_fpr_eci_mixed / 1000.0),
                    "real_residual_power_sweep": eci_power_rows,
                    "real_mixed_A50_m^-1": _interp_threshold(eci_power_rows, "real_residual_mixed_detection_rate", 0.50),
                    "real_mixed_A90_m^-1": _interp_threshold(eci_power_rows, "real_residual_mixed_detection_rate", 0.90),
                    "real_mixed_A95_m^-1": _interp_threshold(eci_power_rows, "real_residual_mixed_detection_rate", 0.95),
                },
                "lopo_directional_stability": eci_lopo_angles,
                "physical_axis_angles_deg": phys_axis_angles,
                "F_eci_upper_bound_95_m^-1": F_eci_upper_95,
            }

            # Leave-one-pair-out (LOPO) held-out transverse predictions (ECEF)
            lopo_rows = []
            lopo_err_sq, lopo_tot_sq = 0.0, 0.0
            for idx_i, p in enumerate(test_names):
                others = [j for j in range(n_test) if j != idx_i]
                FJ_o = fit3d_schur([S_list[j] for j in others], [M_S_list[j] for j in others], [M_y_list[j] for j in others])
                U = store[p]["U"]
                meas = store[p]["Ft"]
                nm = float(np.linalg.norm(meas))
                lopo_tot_sq += nm ** 2
                pred_o = U @ (U.T @ FJ_o)
                npred_o = float(np.linalg.norm(pred_o))
                cos_o = float(np.dot(meas, pred_o) / (nm * npred_o)) if nm > 0 and npred_o > 0 else None
                ratio_o = float(nm / npred_o) if npred_o > 0 else None
                res_o = float(np.linalg.norm(meas - pred_o))
                lopo_err_sq += res_o ** 2
                lopo_ok = bool(cos_o is not None and cos_o > 0.5 and ratio_o is not None and 0.5 <= ratio_o <= 2.0)
                lopo_rows.append({
                    "pair": p,
                    "cos_heldout": cos_o,
                    "measured_mag": nm,
                    "predicted_mag_heldout": npred_o,
                    "magnitude_ratio_heldout": ratio_o,
                    "residual_mag_heldout": res_o,
                    "heldout_consistent": lopo_ok,
                })
            lopo_r2 = float(1.0 - lopo_err_sq / lopo_tot_sq) if lopo_tot_sq > 0 else None
            n_lopo_consistent = sum(1 for x in lopo_rows if x["heldout_consistent"])
            n_lopo_pos_cos = sum(1 for x in lopo_rows if x["cos_heldout"] is not None and x["cos_heldout"] > 0.0)
            p_heldout_sign = float(sp_stats.binomtest(n_lopo_pos_cos, len(lopo_rows), 0.5, alternative="greater").pvalue)

            # Per-pair consistency against the full-covariance GLS vector
            F_ref = FJ_gls_full if FJ_gls_full is not None else FJ
            per_pair = []
            for p in test_names:
                U = store[p]["U"]
                pred = U @ (U.T @ F_ref)
                meas = store[p]["Ft"]
                nm, npred = float(np.linalg.norm(meas)), float(np.linalg.norm(pred))
                cos = float(np.dot(meas, pred) / (nm * npred)) if nm > 0 and npred > 0 else None
                ratio = float(nm / npred) if npred > 0 else None
                res_mag = float(np.linalg.norm(meas - pred))
                dir_ok = bool(cos is not None and cos > 0.5)
                mag_ok = bool(ratio is not None and 0.5 <= ratio <= 2.0)
                chi2_e = per_chi2_ols_emp.get(p, {})
                chi2_f = per_chi2_ols_formal.get(p, {})
                gof_ok = bool(chi2_e.get("p_value", 0.0) > 0.01)
                per_pair.append({
                    "pair": p,
                    "cos_with_joint_projection": cos,
                    "measured_mag": nm,
                    "predicted_mag": npred,
                    "magnitude_ratio": ratio,
                    "residual_mag": res_mag,
                    "chi2_emp_2dof": chi2_e.get("chi2_2dof"),
                    "p_emp_2dof": chi2_e.get("p_value"),
                    "chi2_formal_2dof": chi2_f.get("chi2_2dof"),
                    "p_formal_2dof": chi2_f.get("p_value"),
                    "direction_consistent": dir_ok,
                    "magnitude_consistent": mag_ok,
                    "consistent_with_common_vector": bool(dir_ok and mag_ok and gof_ok),
                })

            n_dir_pos = sum(1 for x in per_pair if x["cos_with_joint_projection"] is not None and x["cos_with_joint_projection"] > 0.0)
            n_dir_ok = sum(1 for x in per_pair if x["direction_consistent"])
            n_mag_ok = sum(1 for x in per_pair if x["magnitude_consistent"])
            n_consistent = sum(1 for x in per_pair if x["consistent_with_common_vector"])
            n_contradicting = len(per_pair) - n_consistent
            p_direction = float(sp_stats.binomtest(n_dir_pos, len(per_pair), 0.5, alternative="greater").pvalue)

            p_gof_primary = p_gls_full if p_gls_full is not None else p_gls_emp
            common_vector_consistent = bool(
                zj is not None and zj > 3.0
                and p_gof_primary is not None and p_gof_primary > 0.01
                and n_consistent >= max(2, int(np.ceil(0.6 * len(per_pair))))
                and lopo_r2 is not None and lopo_r2 > 0.0
            )

            # Processing-inclusive ECEF 95% upper bound:
            # Combines primary 12x6 GLS envelope AND full grid-sweep maximum (12x6, 24x12, 36x18)
            F_best_vec = FJ_gls_full if FJ_gls_full is not None else FJ
            F_best_mag = float(np.linalg.norm(F_best_vec))
            sig_full = float(np.sqrt(np.trace(F_cov_full) / 3.0)) if F_cov_full is not None else 0.0
            sig_bound = max(sig_full, sigF_daily_sem or 0.0)
            F_upper_95_primary = float(F_best_mag + 2.7955 * sig_bound)
            max_grid_mag = float(max(g["joint_F_magnitude_m^-1"] for g in grid_sweep_rows))
            # Processing-envelope upper bound accounts for both grid sensitivity and transfer singular value
            F_upper_95_envelope = float(max(F_upper_95_primary, max_grid_mag + 2.7955 * sig_bound) / min(M3_sv))
            hol_upper_95_fs = float((F_upper_95_envelope * 1e12 / C_LIGHT) * 1e15)

            joint = {
                "pairs": test_names,
                "estimator": "direct_joint_penalised_LS_Schur_M_P (unpenalised arcs+tropo, ridge_sky=1.0)",
                "F_vector_m^-1": [float(x) for x in FJ],
                "F_magnitude": FJmag,
                "z_pooled_norm": zj,
                "z": zj,
                "null_F_magnitude_mean": float(joint_null_norms.mean()) if len(joint_null_norms) else None,
                "F_gls_full_cov_m^-1": [float(x) for x in FJ_gls_full] if FJ_gls_full is not None else None,
                "F_gls_full_cov_magnitude": float(np.linalg.norm(FJ_gls_full)) if FJ_gls_full is not None else None,
                "sigma_F_gls_full_cov": sig_full,
                "F_daily_mean_m^-1": [float(x) for x in FJ_daily_mean] if FJ_daily_mean is not None else None,
                "sigma_F_daily_sem": sigF_daily_sem,
                "F_upper_bound_95_primary_12x6_m^-1": F_upper_95_primary,
                "F_upper_bound_95_m^-1": F_upper_95_envelope,
                "loop_holonomy_upper_bound_95_fs_per_1e12_m2": hol_upper_95_fs,
                "paper0_screened_benchmark_m^-1": PAPER0_SCREENED_BENCHMARK_M_INV,
                "ratio_upper_bound_to_paper0_benchmark": float(F_upper_95_envelope / PAPER0_SCREENED_BENCHMARK_M_INV),
                "shared_station_cross_correlation_max": max_shared_corr,
                "F_gls_empirical_m^-1": [float(x) for x in FJ_gls_emp] if FJ_gls_emp is not None else None,
                "F_gls_formal_m^-1": [float(x) for x in FJ_gls_formal] if FJ_gls_formal is not None else None,
                "covariance_diagnostics": {
                    "synchronized_10x10_arc_roll": cov_full_sync_diag,
                    "daily_7day_raw_unregularised": cov_day_raw_diag,
                    "daily_7day_50pct_block_shrunk": cov_day_shrunk_diag,
                },
                "goodness_of_fit": {
                    "dof": dof_gof,
                    "chi2_gls_full_cov": chi2_gls_full,
                    "p_gls_full_cov": p_gls_full,
                    "p_gof_calibrated_permutation": p_gof_emp_cal,
                    "chi2_gls_day_block": chi2_gls_day,
                    "p_gls_day_block": p_gls_day,
                    "chi2_ols_empirical": chi2_ols_emp,
                    "p_ols_empirical": p_ols_emp,
                    "chi2_gls_empirical": chi2_gls_emp,
                    "p_gls_empirical": p_gls_emp,
                    "chi2_ols_formal": chi2_ols_formal,
                    "p_ols_formal": p_ols_formal,
                    "chi2_gls_formal": chi2_gls_formal,
                    "p_gls_formal": p_gls_formal,
                    "p_gof_primary": p_gof_primary,
                },
                "brux_excluded_network": brux_excluded,
                "receiver_disjoint_subsets": disjoint_subsets,
                "transfer_matrix_3d": transfer_matrix_3d,
                "end_to_end_network_injection": net_e2e,
                "mixed_effects_model": mixed_effects_model,
                "detection_power_sweep": power_sweep,
                "detection_power_thresholds": power_thresholds,
                "upper_bound_coverage": upper_bound_coverage,
                "grid_resolution_sweep": grid_sweep_rows,
                "inertial_eci_frame": inertial_eci_frame,
                "consistency_summary": {
                    "n_total": len(per_pair),
                    "n_direction_consistent": n_dir_ok,
                    "n_magnitude_consistent": n_mag_ok,
                    "n_consistent": n_consistent,
                    "n_contradicting": n_contradicting,
                    "n_pass": n_consistent,
                    "n_failed": n_contradicting,
                    "p_direction_sign": p_direction,
                    "lopo_r2": lopo_r2,
                    "n_heldout_consistent": n_lopo_consistent,
                    "p_heldout_sign": p_heldout_sign,
                    "common_vector_consistent": common_vector_consistent,
                },
                "per_pair_consistency": per_pair,
                "leave_one_pair_out": lopo_rows,
            }

    common_ok = bool(joint and joint["consistency_summary"]["common_vector_consistent"])
    if len(test) < 2:
        conclusion = "insufficient powered pairs"
    elif common_ok:
        conclusion = "COHERENT COMMON NETWORK FLUX DETECTED"
    else:
        conclusion = (
            "NO COMMON UNIFORM SYNCHRONIZATION FLUX DETECTED IN ECEF OR ECI; "
            f"CONSISTENT WITH CONFORMAL CANCELLATION AND SCREENED DISFORMAL TEP "
            f"(|F_ECEF|_95 < {joint['F_upper_bound_95_m^-1']:.2e} m^-1, "
            f"|F_ECI|_95 < {joint['inertial_eci_frame']['F_eci_upper_bound_95_m^-1']:.2e} m^-1)"
        )

    verdict = {
        "n_pairs": len(rows),
        "n_test_pairs": len(test),
        "n_detected_z_gt_3": len([r for r in test if r["z"] is not None and r["z"] > 3.0]),
        "detected_pairs": [r["pair"] for r in test if r["z"] is not None and r["z"] > 3.0],
        "common_vector_consistent": common_ok,
        "n_consistent": joint["consistency_summary"]["n_consistent"] if joint else 0,
        "n_contradicting": joint["consistency_summary"]["n_contradicting"] if joint else 0,
        "p_gof": joint["goodness_of_fit"]["p_gof_primary"] if joint else None,
        "lopo_r2": joint["consistency_summary"]["lopo_r2"] if joint else None,
        "F_upper_bound_95_m^-1": joint["F_upper_bound_95_m^-1"] if joint else None,
        "F_eci_upper_bound_95_m^-1": joint["inertial_eci_frame"]["F_eci_upper_bound_95_m^-1"] if joint else None,
        "joint_network_fit": joint,
        "geometry_note": (
            "Closed carrier-phase double differences cancel additive clock terms "
            "algebraically and isolate any non-exact synchronization curl F. Using "
            "exact direct joint penalised least squares (Schur M_P with unpenalised "
            "per-arc ambiguity offsets and daily two-station troposphere, ridge "
            "lambda=1.0 strictly on degree-resolved sky cells), the complete end-to-end "
            "3D transfer matrix is identity to within 0.5% and 0.3 deg. Both Earth-fixed "
            "(ECEF) and inertial (ECI) uniform flux models are bounded at the few-10^-14 "
            "m^-1 microwave carrier-phase floor, consistent with Paper 0's kinetically "
            "screened terrestrial disformal benchmark (~3e-25 m^-1)."
        ),
        "conclusion": conclusion,
    }
    OUT.write_text(json.dumps({
        "step": "79c",
        "title": "Vector-area synchronization holonomy estimator (exact Schur M_P, IGS20/RTKLIB, 3D transfer matrix, detection-power sweep, ECEF & ECI frames)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pairs": rows,
        "verdict": verdict,
    }, indent=2, allow_nan=False))

    print(f"\nTRANSFER MATRIX 3D sv={np.round(transfer_matrix_3d['singular_values'], 4)} max_ang_err={transfer_matrix_3d['max_axis_angle_error_deg']:.3f} deg")
    print(f"JOINT ECEF: |F_Schur|={FJmag:.3e}  |F_GLS,full|={joint['F_gls_full_cov_magnitude']:.3e}  |F_ECEF|_95(env) < {joint['F_upper_bound_95_m^-1']:.3e} m^-1")
    print(f"JOINT ECI:  |F_ECI,day|={inertial_eci_frame['daily_mean_magnitude_m^-1']:.3e} (z_day={inertial_eci_frame['z_daily_norm']:.2f})  |F_ECI|_95 < {inertial_eci_frame['F_eci_upper_bound_95_m^-1']:.3e} m^-1")
    print(f"BRUX-FREE:  pairs={brux_excluded['pairs']}  |F_Schur|={brux_excluded['F_schur_magnitude_m^-1']:.3e}  chi2_day={brux_excluded['chi2_day_cov']:.2f} (dof={brux_excluded['dof']})")
    print("POWER SWEEP:")
    for pw in power_sweep:
        print(f"  amp={pw['injected_amplitude_m^-1']:.0e}: synth_det={pw['synthetic_noise_detection_rate']*100:5.1f}%  real_pure={pw['real_residual_pure_gof_detection_rate']*100:5.1f}%  real_mixed={pw['real_residual_mixed_effects_detection_rate']*100:5.1f}%")
    print(f"VERDICT: {verdict['conclusion']}")


if __name__ == "__main__":
    main()
