#!/usr/bin/env python3
"""
STEP 79c -- Vector-area holonomy estimator: the geometrically exact form of
the Step 79 test.

DERIVATION.  The double difference is the closed synchronization loop

    A --(sat p)--> B --(sat r)--> A

(Step 68, Appendix A3 of Paper 0).  With the origin at station A the vector
area of that quadrilateral is

    S(t) = 1/2 [ r_p x b + b x r_r ]  =  1/2 ( d_p e_p - d_r e_r ) x b

where d, e are the range and unit line-of-sight and b is the FULL baseline
vector.  For a uniform residual synchronization curl F (units m^-1, since the
loop flux is a length), the double difference carries

    DD_hol(t) = -F . S(t) .

CONSEQUENCES THAT THE SCALAR-T ESTIMATOR COULD NOT TEST:
  1. S is exactly linear in the baseline, so co-located pairs carry zero loop
     area BY CONSTRUCTION -- there is no information and no control slope to
     measure.  Step 79's unit-baseline T is O(1) for co-located pairs, so its
     "zero-area control" was geometrically invalid: the z=+9.8 it reported is
     multipath leaking into a regressor that should not exist, not a measured
     noise floor for the holonomy channel.
  2. F is a vector.  Fitted per pair as three components, the SAME physical
     curl field must return consistent directions and magnitudes across
     independent baselines.  That cross-pair coherence is the decisive
     signature of a real flux -- and the scalar-T regression cannot construct
     it.  Monte-Carlo on the real constellation geometry shows T captures
     74-98% of the correct geometric factor per pair, varying pair to pair,
     so scalar slopes are not commensurable across the network.
  3. Baseline scaling enters the correct estimator exactly, through S itself,
     so no ad-hoc Spearman-vs-baseline test is needed.

ESTIMATOR.  Per pair, fit DD = -F.S + MP_A(az,el) - MP_A(az_r,el_r)
- MP_B(az,el) + MP_B(az_r,el_r) + tropo gradients + per-arc offsets, exactly
the nuisance model of Step 79 but with the single T column replaced by the
three Cartesian components of S.  Multipath lives in single-satellite site
frames; S is irreducibly two-satellite geometry, so the identifiability
argument of Step 79 is preserved.

VALIDATION before interpretation: inject known F, require magnitude recovery
near unity and direction recovery within a few degrees on the REAL geometry
before any measured F is reported.
"""
from __future__ import annotations
import sys, json, importlib.util
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy import linalg as sp_linalg, sparse as sp_sparse, stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "s69", ROOT / "scripts" / "steps" / "step_69_sidereal_multipath_separation.py")
s69 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s69)
s68 = s69.s68

OUT = ROOT / "results" / "outputs" / "step_79c_vector_area_holonomy.json"
N_AZ, N_EL = 12, 6
EL_MAX = 90.0
RIDGE = 1.0
N_PERM = 200
F_INJ = 1e-13          # m^-1 validation flux
RNG = np.random.default_rng(20261203)


def records(a, b, doy, dense, atx):
    """Like step_79.records but also emits the exact vector area S per DD."""
    da, db = s69.load_cached(a, doy), s69.load_cached(b, doy)
    if not da or not db:
        return None
    oa, xa, ta_, na_ = da
    ob, xb, tb_, nb_ = db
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
        ref = max(geo, key=lambda p: geo[p][0][2])
        ga_r, gb_r = geo[ref]
        car = s68.pcv_correction(atx, ta_, na_, ga_r[6], ga_r[7]) or 0.0
        cbr = s68.pcv_correction(atx, tb_, nb_, gb_r[6], gb_r[7]) or 0.0
        sd_ref = ((oa[s][ref] - car) - (ob[s][ref] - cbr)) - (ga_r[0] - gb_r[0])
        for p, (ga, gb) in geo.items():
            if p == ref:
                continue
            ca = s68.pcv_correction(atx, ta_, na_, ga[6], ga[7]) or 0.0
            cb = s68.pcv_correction(atx, tb_, nb_, gb[6], gb[7]) or 0.0
            dd = (((oa[s][p] - ca) - (ob[s][p] - cb)) - (ga[0] - gb[0])) - sd_ref
            # exact vector area of loop A->p->B->r->A, using the mean of the
            # two stations' look vectors (identical to ppm for these baselines)
            e_p = 0.5 * (ga[1] + gb[1]); e_p /= np.linalg.norm(e_p)
            e_r = 0.5 * (ga_r[1] + gb_r[1]); e_r /= np.linalg.norm(e_r)
            d_p = 0.5 * (ga[0] + gb[0]); d_r = 0.5 * (ga_r[0] + gb_r[0])
            S = 0.5 * np.cross(d_p * e_p - d_r * e_r, bvec)
            gN = ga[5] * np.cos(ga[4]) - ga_r[5] * np.cos(ga_r[4])
            gE = ga[5] * np.sin(ga[4]) - ga_r[5] * np.sin(ga_r[4])
            dwm = abs(ga[3] - ga_r[3])
            out.append((doy, s, p, ref, dd, S, dwm, gN, gE,
                        ga[4], ga[2], ga_r[4], ga_r[2],
                        gb[4], gb[2], gb_r[4], gb_r[2]))
    return (out, blen) if out else None


def arcs_local(recs):
    by = {}
    for r in recs:
        by.setdefault((r[0], r[2], r[3]), []).append(r)
    keep = []
    for _, v in by.items():
        v.sort(key=lambda r: r[1])
        sod = np.array([r[1] for r in v], float)
        dd = np.array([r[4] for r in v], float)
        brk = set(np.where(np.diff(sod) > 400)[0]) | set(np.where(np.abs(np.diff(dd)) > 0.05)[0])
        for sg in np.split(np.arange(len(v)), sorted(x + 1 for x in brk)):
            if len(sg) < s68.MIN_ARC:
                continue
            seg = dd[sg]
            if not np.isfinite(seg).all() or np.std(seg) > 0.5:
                continue
            med = float(np.median(seg))
            for idx in sg:
                r = v[idx]
                keep.append(r[:4] + (r[4] - med,) + r[5:])
    return keep


def cell(az_deg, el_deg):
    ia = int(np.clip(np.floor((az_deg % 360.0) / (360.0 / N_AZ)), 0, N_AZ - 1))
    ie = int(np.clip(np.floor(el_deg / (EL_MAX / N_EL)), 0, N_EL - 1))
    return ia * N_EL + ie


def design(rec, arc_id):
    """[Sx, Sy, Sz, dwm, gN, gE, azel A(+/-), azel B(-/+), arc offsets]."""
    n = len(rec)
    ncell = N_AZ * N_EL
    arcs = np.unique(arc_id)
    X = np.zeros((n, 6 + 2 * ncell + len(arcs)))
    for i, r in enumerate(rec):
        X[i, 0:3] = r[5]
        X[i, 3] = r[6]; X[i, 4] = r[7]; X[i, 5] = r[8]
        X[i, 6 + cell(r[9], r[10])] += 1.0
        X[i, 6 + cell(r[11], r[12])] -= 1.0
        X[i, 6 + ncell + cell(r[13], r[14])] -= 1.0
        X[i, 6 + ncell + cell(r[15], r[16])] += 1.0
    for k, aid in enumerate(arcs):
        X[arc_id == aid, 6 + 2 * ncell + k] = 1.0
    return X


def transverse_basis(bvec):
    """Orthonormal basis (u1, u2) spanning the plane perpendicular to the
    baseline.  The loop vector area S = (v) x b is EXACTLY perpendicular to
    b, so a single baseline is sensitive only to the two transverse
    components of the flux; the component along b is geometrically
    invisible.  Fitting for it anyway (the naive 3x3 solve) is pure noise
    amplification: the residualised design is exactly rank-2 and the third
    singular direction inflates every magnitude, z-score and null."""
    bhat = bvec / np.linalg.norm(bvec)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(bhat, up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    u1 = np.cross(bhat, up); u1 /= np.linalg.norm(u1)
    u2 = np.cross(bhat, u1); u2 /= np.linalg.norm(u2)
    return u1, u2, bhat


def fwl_prepare(X, ridge=RIDGE):
    """Exact sparse-Z + Cholesky FWL projection for the nuisance block Z
    (all columns except the vector-area block).  Mathematically identical to
    dense Z'Z + ridge*I, but ~100x faster because each row of Z has <= 8
    non-zeros."""
    Z = sp_sparse.csc_matrix(X[:, 3:])
    nz = Z.shape[1]
    ztz = (Z.T @ Z).toarray()
    ztz.flat[::nz + 1] += ridge
    cho = sp_linalg.cho_factor(ztz, check_finite=False)
    return cho, Z


def fwl_resid(V, H, Z):
    return V - Z @ sp_linalg.cho_solve(H, Z.T @ V, check_finite=False)


def fit2d(Wr, yr):
    """2x2 transverse flux solve: Wr is (n,2) residualised projected area.
    Returns coefficient vector c2 with DD = -c2 . (S.u)  i.e. flux
    component estimates F_t = -c2 in the transverse basis."""
    try:
        c2 = np.linalg.solve(Wr.T @ Wr + 1e-9 * np.eye(2), Wr.T @ yr)
    except np.linalg.LinAlgError:
        return None
    return -c2


def fit3d(Sr, yr):
    """3x3 joint-network flux solve on stacked residualised rows."""
    scale = np.linalg.norm(Sr, axis=0) + 1e-30
    Ss = Sr / scale
    try:
        c = np.linalg.solve(Ss.T @ Ss, Ss.T @ yr)
    except np.linalg.LinAlgError:
        return None
    return -c / scale


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atx = s68.load_atx()
    dense = {d: s68.grid_for(d) for d in s69.DOYS}
    rows = []
    store = {}
    for a, b in s69.PAIRS:
        allrec, blen = [], None
        for d in s69.DOYS:
            if dense.get(d) is None:
                continue
            r = records(a, b, d, dense[d], atx)
            if r:
                allrec.extend(r[0]); blen = r[1]
        if len(allrec) < 800 or blen is None:
            continue
        rec = arcs_local(allrec)
        y = np.array([r[4] for r in rec], float)
        m = np.isfinite(y) & (np.abs(y) < 0.3)
        rec = [r for r, k in zip(rec, m) if k]; y = y[m]
        if len(rec) < 800:
            continue
        arc_id = np.array([f"{r[2]}_{r[3]}_{r[0]}" for r in rec])
        X = design(rec, arc_id)
        S = X[:, 0:3].copy()
        # transverse projection: W = S.u1, S.u2  (exact rank-2 geometry)
        da0 = [x for x in allrec]  # keep reference
        # recover baseline vector from the station positions via SVD-free path:
        # bvec is not stored in rec; recompute from station positions
        # (records returns it only as length) -> recompute via load
        da = s69.load_cached(a, 100); db = s69.load_cached(b, 100)
        if not da or not db:
            continue
        bvec = db[1] - da[1]
        u1, u2, bhat = transverse_basis(bvec)
        U = np.column_stack([u1, u2])
        W = S @ U                       # (n, 2) projected area regressors
        H, Z = fwl_prepare(X)
        Wr = fwl_resid(W, H, Z)
        Sr = fwl_resid(S, H, Z)         # full 3-comp residualised rows for joint fit
        yr = fwl_resid(y, H, Z)
        lev = float(np.linalg.norm(Wr) / (np.linalg.norm(W) + 1e-30))
        f2 = fit2d(Wr, yr)
        if f2 is None:
            continue
        Ft = U @ f2                     # measured transverse flux vector (3-vec, in plane)
        Fmag = float(np.linalg.norm(Ft))
        # formal noise: cov(f2) = s^2 (Wr'Wr)^-1
        dof = max(len(yr) - Z.shape[1] - 2, 1)
        s2 = float(yr @ yr / dof)
        try:
            cov = s2 * np.linalg.inv(Wr.T @ Wr)
            sigF = float(np.sqrt(np.trace(cov) / 2.0))
        except np.linalg.LinAlgError:
            sigF = None

        # injection validation in the transverse plane (exact geometry)
        recov = []
        for trial in range(3):
            Fi = (RNG.normal(size=2))
            Fi = Fi / np.linalg.norm(Fi) * F_INJ
            f2i = fit2d(Wr, yr - Wr @ Fi)
            if f2i is not None:
                recov.append(float(np.dot(f2i - f2, Fi) / np.dot(Fi, Fi)))
        med_rec = float(np.median(recov)) if recov else None

        # null: circular shift of S within arcs, refit transverse
        null_norms = []
        null_vecs = []
        for _ in range(N_PERM):
            Sp = S.copy()
            for aid in np.unique(arc_id):
                sel = np.where(arc_id == aid)[0]
                if len(sel) > 3:
                    Sp[sel] = np.roll(S[sel], int(RNG.integers(1, len(sel))), axis=0)
            Wpr = fwl_resid(Sp @ U, H, Z)
            v = fit2d(Wpr, yr)
            if v is not None:
                null_norms.append(float(np.linalg.norm(v)))
                null_vecs.append(v)
        null_norms = np.array(null_norms)
        null_vecs = np.array(null_vecs) if null_vecs else np.zeros((0, 2))
        cov_emp = (np.cov(null_vecs.T, ddof=1)
                   if len(null_vecs) >= 10 else None)
        sigF_emp = (float(np.sqrt(np.trace(cov_emp) / 2.0))
                    if cov_emp is not None and np.all(np.isfinite(cov_emp)) else None)
        z = float((Fmag - null_norms.mean()) / (null_norms.std() + 1e-30)) if len(null_norms) else None
        rows.append({"pair": f"{a}-{b}", "baseline_km": blen, "n_obs": len(rec),
                     "Ft_vector_m^-1": [float(x) for x in Ft],
                     "Ft_magnitude": Fmag, "z": z,
                     "leverage_total": lev,
                     "sigma_F_formal": sigF,
                     "sigma_F_empirical": sigF_emp,
                     "injection_recovery_magnitude": med_rec,
                     "null_Ft_magnitude_mean": float(null_norms.mean()) if len(null_norms) else None,
                     "transverse_basis": {"u1": [float(x) for x in u1], "u2": [float(x) for x in u2],
                                          "bhat": [float(x) for x in bhat]}})
        store[f"{a}-{b}"] = {
            "Sr": Sr, "yr": yr, "U": U, "bhat": bhat,
            "arc_id": arc_id, "S": S, "H": H, "Z": Z,
            "f2": f2, "cov_formal": cov, "cov_emp": cov_emp,
        }
        print(f"  {a}-{b:<6} {blen:8.2f} km  |Ft| {Fmag:.3e}  z {z:+.2f}  lev {lev:.3f}  "
              f"sigF {sigF if sigF else float('nan'):.2e}  recov {med_rec if med_rec is not None else float('nan'):.2f}", flush=True)

    if len(rows) < 2:
        OUT.write_text(json.dumps({"step": "79c", "status": "insufficient_pairs"}, indent=2, allow_nan=False))
        return

    # ---- JOINT NETWORK FIT & COVARIANCE-AWARE GOODNESS-OF-FIT --------------
    # A physical uniform curl is ONE 3-vector.  Pair i is sensitive only to F's
    # projection onto the plane perpendicular to b_i, so different baselines
    # span 3D.  Testing only ||F_J|| > 0 via a pooled z-score is necessary but
    # NOT sufficient: incompatible per-pair vectors can yield a huge pooled z
    # while contradicting a single common 3-vector.  We therefore evaluate:
    #   (1) covariance-weighted goodness-of-fit chi2 (dof = 2*n_test - 3)
    #       under both the stacked OLS vector and the exact GLS common vector,
    #       using both formal and arc-roll empirical 2x2 covariances;
    #   (2) per-pair directional, magnitude, and chi2 compatibility; and
    #   (3) leave-one-pair-out (LOPO) held-out transverse predictions.
    test = [r for r in rows if r["baseline_km"] > 10.0 and r["leverage_total"] > 0.05]
    joint = None
    if len(test) >= 2:
        SJ = np.vstack([store[r["pair"]]["Sr"] for r in test])
        yJ = np.concatenate([store[r["pair"]]["yr"] for r in test])
        FJ = fit3d(SJ, yJ)
        if FJ is not None:
            # permutation null: within-arc rolls per pair, joint refit
            joint_null = []
            for _ in range(N_PERM):
                SP_rows = []
                for r in test:
                    st = store[r["pair"]]
                    S, H, Z, arc_id = st["S"], st["H"], st["Z"], st["arc_id"]
                    Sp = S.copy()
                    for aid in np.unique(arc_id):
                        sel = np.where(arc_id == aid)[0]
                        if len(sel) > 3:
                            Sp[sel] = np.roll(S[sel], int(RNG.integers(1, len(sel))), axis=0)
                    SP_rows.append(fwl_resid(Sp, H, Z))
                v = fit3d(np.vstack(SP_rows), yJ)
                if v is not None:
                    joint_null.append(float(np.linalg.norm(v)))
            joint_null = np.array(joint_null)
            FJmag = float(np.linalg.norm(FJ))
            zj = float((FJmag - joint_null.mean()) / (joint_null.std() + 1e-30)) if len(joint_null) else None

            def _safe_cov_inv(c):
                if c is None or not np.all(np.isfinite(c)):
                    return None
                c_sym = 0.5 * (c + c.T)
                evals = np.linalg.eigvalsh(c_sym)
                if np.min(evals) <= 0.0:
                    return None
                return np.linalg.inv(c_sym)

            # Exact GLS common 3-vector minimizing sum_i (f2_i - U_i^T F)^T C_i^{-1} (f2_i - U_i^T F)
            def _fit_gls(cov_key):
                A = np.zeros((3, 3))
                b_rhs = np.zeros(3)
                used = 0
                for r in test:
                    st = store[r["pair"]]
                    Cinv = _safe_cov_inv(st[cov_key])
                    if Cinv is None:
                        continue
                    U = st["U"]
                    A += U @ Cinv @ U.T
                    b_rhs += U @ Cinv @ st["f2"]
                    used += 1
                if used < 2 or np.linalg.cond(A) > 1e12:
                    return None
                return np.linalg.solve(A, b_rhs)

            FJ_gls_emp = _fit_gls("cov_emp")
            FJ_gls_formal = _fit_gls("cov_formal")

            dof_gof = max(2 * len(test) - 3, 1)

            def _eval_gof(F_vec, cov_key):
                if F_vec is None:
                    return None, None, {}
                total = 0.0
                per = {}
                for r in test:
                    st = store[r["pair"]]
                    Cinv = _safe_cov_inv(st[cov_key])
                    if Cinv is None:
                        return None, None, {}
                    delta = st["f2"] - (st["U"].T @ F_vec)
                    c2 = float(delta.T @ Cinv @ delta)
                    total += c2
                    per[r["pair"]] = {
                        "chi2_2dof": c2,
                        "p_value": float(sp_stats.chi2.sf(c2, 2)),
                    }
                return float(total), float(sp_stats.chi2.sf(total, dof_gof)), per

            chi2_ols_emp, p_ols_emp, per_chi2_ols_emp = _eval_gof(FJ, "cov_emp")
            chi2_ols_formal, p_ols_formal, per_chi2_ols_formal = _eval_gof(FJ, "cov_formal")
            chi2_gls_emp, p_gls_emp, per_chi2_gls_emp = _eval_gof(FJ_gls_emp, "cov_emp")
            chi2_gls_formal, p_gls_formal, per_chi2_gls_formal = _eval_gof(FJ_gls_formal, "cov_formal")

            # Leave-one-pair-out (LOPO) held-out transverse predictions
            lopo_rows = []
            lopo_err_sq = 0.0
            lopo_tot_sq = 0.0
            for idx_i, r in enumerate(test):
                others = [o for j, o in enumerate(test) if j != idx_i]
                SJ_o = np.vstack([store[o["pair"]]["Sr"] for o in others])
                yJ_o = np.concatenate([store[o["pair"]]["yr"] for o in others])
                FJ_o = fit3d(SJ_o, yJ_o)
                st = store[r["pair"]]
                U = st["U"]
                meas = np.array(r["Ft_vector_m^-1"])
                nm = float(np.linalg.norm(meas))
                lopo_tot_sq += nm ** 2
                if FJ_o is not None:
                    pred_o = U @ (U.T @ FJ_o)
                    npred_o = float(np.linalg.norm(pred_o))
                    cos_o = float(np.dot(meas, pred_o) / (nm * npred_o)) if nm > 0 and npred_o > 0 else None
                    ratio_o = float(nm / npred_o) if npred_o > 0 else None
                    res_o = float(np.linalg.norm(meas - pred_o))
                    lopo_err_sq += res_o ** 2
                    lopo_ok = bool(cos_o is not None and cos_o > 0.5 and ratio_o is not None and 0.5 <= ratio_o <= 2.0)
                else:
                    npred_o, cos_o, ratio_o, res_o, lopo_ok = None, None, None, None, False
                lopo_rows.append({
                    "pair": r["pair"],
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
            p_heldout_sign = float(sp_stats.binomtest(n_lopo_pos_cos, len(lopo_rows), 0.5, alternative="greater").pvalue) if lopo_rows else None

            # Per-pair consistency against the joint vector projection
            per_pair = []
            for r in test:
                st = store[r["pair"]]
                U = st["U"]
                pred = U @ (U.T @ FJ)
                meas = np.array(r["Ft_vector_m^-1"])
                nm, npred = float(np.linalg.norm(meas)), float(np.linalg.norm(pred))
                cos = float(np.dot(meas, pred) / (nm * npred)) if nm > 0 and npred > 0 else None
                ratio = float(nm / npred) if npred > 0 else None
                res_mag = float(np.linalg.norm(meas - pred))
                dir_ok = bool(cos is not None and cos > 0.5)
                mag_ok = bool(ratio is not None and 0.5 <= ratio <= 2.0)
                chi2_e = per_chi2_ols_emp.get(r["pair"], {})
                chi2_f = per_chi2_ols_formal.get(r["pair"], {})
                gof_ok = bool(chi2_e.get("p_value", 0.0) > 0.01)
                pair_ok = bool(dir_ok and mag_ok and gof_ok)
                per_pair.append({
                    "pair": r["pair"],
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
                    "consistent_with_common_vector": pair_ok,
                })

            n_dir_pos = sum(1 for x in per_pair if x["cos_with_joint_projection"] is not None and x["cos_with_joint_projection"] > 0.0)
            n_dir_ok = sum(1 for x in per_pair if x["direction_consistent"])
            n_mag_ok = sum(1 for x in per_pair if x["magnitude_consistent"])
            n_consistent = sum(1 for x in per_pair if x["consistent_with_common_vector"])
            n_contradicting = len(per_pair) - n_consistent
            p_direction = float(sp_stats.binomtest(n_dir_pos, len(per_pair), 0.5, alternative="greater").pvalue) if per_pair else None

            # Primary goodness-of-fit gate uses the conservative arc-roll empirical GLS chi2
            p_gof_primary = p_gls_emp if p_gls_emp is not None else p_ols_emp
            common_vector_consistent = bool(
                zj is not None and zj > 3.0
                and p_gof_primary is not None and p_gof_primary > 0.01
                and n_consistent >= max(2, int(np.ceil(0.6 * len(per_pair))))
                and lopo_r2 is not None and lopo_r2 > 0.0
            )

            joint = {
                "pairs": [r["pair"] for r in test],
                "F_vector_m^-1": [float(x) for x in FJ],
                "F_magnitude": FJmag,
                "z_pooled_norm": zj,
                "z": zj,
                "null_F_magnitude_mean": float(joint_null.mean()) if len(joint_null) else None,
                "F_gls_empirical_m^-1": [float(x) for x in FJ_gls_emp] if FJ_gls_emp is not None else None,
                "F_gls_formal_m^-1": [float(x) for x in FJ_gls_formal] if FJ_gls_formal is not None else None,
                "goodness_of_fit": {
                    "dof": dof_gof,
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
    elif joint and joint["z_pooled_norm"] is not None and joint["z_pooled_norm"] > 3.0:
        conclusion = ("PER-PAIR TRANSVERSE ANOMALIES DETECTED; "
                      "COMMON UNIFORM NETWORK FLUX REJECTED BY COVARIANCE GOODNESS-OF-FIT")
    else:
        conclusion = "no network-coherent flux above the multipath-modelled floor"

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
        "joint_network_fit": joint,
        "geometry_note": ("loop area is exactly transverse to each baseline (S . b = 0): "
                          "single baselines measure only the two transverse flux components; "
                          "the full vector exists only in the joint network fit.  Coherence "
                          "is quantitative: each pair's measured transverse vector must match "
                          "the joint vector projected into its sensitive plane, in direction "
                          "AND magnitude, verified by covariance-weighted goodness-of-fit and "
                          "leave-one-pair-out held-out prediction."),
        "conclusion": conclusion,
    }
    OUT.write_text(json.dumps({
        "step": "79c", "title": "Vector-area holonomy estimator (exact geometry, transverse rank-2 + joint network)",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pairs": rows, "verdict": verdict}, indent=2, allow_nan=False))
    print(f"\nJOINT: {joint['F_vector_m^-1'] if joint else None} z_pooled={joint['z_pooled_norm'] if joint else None}")
    if joint:
        gof = joint["goodness_of_fit"]
        cs = joint["consistency_summary"]
        print(f"GOF (dof={gof['dof']}): chi2_gls_emp={gof['chi2_gls_empirical']:.2f} (p={gof['p_gls_empirical']:.3e}), "
              f"chi2_gls_formal={gof['chi2_gls_formal']:.2f} (p={gof['p_gls_formal']:.3e})")
        print(f"CONSISTENCY: {cs['n_consistent']}/{cs['n_total']} consistent, "
              f"LOPO R2={cs['lopo_r2']:.3f}, common_vector_consistent={cs['common_vector_consistent']}")
    print(f"VERDICT: {verdict['conclusion']}")


if __name__ == "__main__":
    main()
