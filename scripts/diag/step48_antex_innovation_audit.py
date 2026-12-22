#!/usr/bin/env python3
"""ANTEX satellite/receiver PCO and causally gated AR(1)-innovation kriging audit for Step 48.

Evaluates the effect of:
  1. Applying igs20_2317.atx active GPS satellite CoM-to-APC radial phase-centre
     offsets (0.576-1.965 m across 31 PRNs in April 2024) and receiver monument
     eccentricity + L1/L2 ionosphere-free PCO/PCV corrections to the raw
     pseudoranges used by all arms.
  2. Replacing unanchored 30-min-detrended level kriging on the compatible
     fixed-wet-delay SPP clock estimator with causally smoothed (5-epoch trailing
     mean, zero lookahead) AR(1)-innovation kriging gated by each target's causal
     pre-window 15-min AR(1) forecast variance (alpha = v_pre / (v_pre + 0.12)),
     backing off automatically on quiet external H-masers.

Outputs: results/outputs/step_48_antex_innovation_audit.json
"""
from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.steps import step_48_three_satellite as step  # noqa: E402
from scripts.steps import step_65_oscillator_screening as s65  # noqa: E402
from scripts.steps import step_68_synchronization_holonomy as s68  # noqa: E402


def load_active_gps_sat_pco_z() -> dict[str, float]:
    atx_text = s68.ATX_PATH.read_text(errors="replace").splitlines()
    sat_pco_z: dict[str, float] = {}
    i = 0
    while i < len(atx_text):
        ln = atx_text[i]
        if "TYPE / SERIAL NO" in ln:
            prn_tok = ln[20:40].strip()
            cur_prn = prn_tok if (len(prn_tok) == 3 and prn_tok.startswith("G") and prn_tok[1:].isdigit()) else None
            pcos: dict[str, float] = {}
            v_from, v_until = (0, 0, 0), (9999, 12, 31)
            j = i + 1
            while j < len(atx_text) and "END OF ANTENNA" not in atx_text[j]:
                lj = atx_text[j]
                if "VALID FROM" in lj:
                    p = lj[:43].split()
                    v_from = (int(p[0]), int(p[1]), int(p[2]))
                elif "VALID UNTIL" in lj:
                    p = lj[:43].split()
                    v_until = (int(p[0]), int(p[1]), int(p[2]))
                elif "START OF FREQUENCY" in lj and cur_prn:
                    freq = lj[3:6].strip()
                    k = j + 1
                    while k < len(atx_text) and "END OF FREQUENCY" not in atx_text[k]:
                        if "NORTH / EAST / UP" in atx_text[k]:
                            pcos[freq] = float(atx_text[k][:60].split()[2]) / 1000.0
                        k += 1
                j += 1
            if cur_prn and v_from <= (2024, 4, 12) <= v_until and "G01" in pcos and "G02" in pcos:
                sat_pco_z[cur_prn] = step.spp.IF_A * pcos["G01"] + step.spp.IF_B * pcos["G02"]
            i = j
        i += 1
    return sat_pco_z


def load_rx_antennas() -> dict[str, tuple[str | None, np.ndarray]]:
    rx_ant: dict[str, tuple[str | None, np.ndarray]] = {}
    for crx in sorted((step.OBS_DIR / "100").glob("*_MO.crx.gz")):
        st_name = crx.name[:4]
        raw = subprocess.run(["gunzip", "-c", str(crx)], capture_output=True).stdout[:32768]
        hdr = subprocess.run(["crx2rnx", "-"], input=raw, capture_output=True).stdout.decode("latin-1", errors="replace")
        typ, dneu = None, np.zeros(3)
        for ln in hdr.splitlines()[:100]:
            if "ANT # / TYPE" in ln:
                typ = ln[20:40].strip()
            elif "ANTENNA: DELTA H/E/N" in ln:
                v = [float(x) for x in ln[:42].split()]
                dneu = np.array([v[2], v[1], v[0]])
            if "END OF HEADER" in ln:
                break
        rx_ant[st_name] = (typ, dneu)
    return rx_ant


def evaluate_config(use_atx: bool, horizon_s: int, sat_pco_z: dict, rx_ant: dict, atx_rx: dict, osc_map: dict) -> dict:
    arms_list = ["pers", "ar1", "phase_level", "phase_ar1_innov", "phase_ar1_gated"]
    res_clk = {k: [] for k in arms_list}
    res_pos = {k: [] for k in arms_list}
    res_pos_q = {k: [] for k in arms_list}

    for doy in step.DAYS:
        rng = np.random.default_rng(20260948 + 977 * doy)
        folder = step.CACHE / "stations" / step._station_version(doy)
        cand = sorted({p.name[:4] for p in (step.OBS_DIR / str(doy)).glob("*_MO.crx.gz")})
        prior = step._load_phase_gram_prev_day(doy - 1, cand)
        data, xyz, enu_axes = {}, {}, {}
        for n in sorted(prior["names"]):
            p = folder / f"{n}_{doy}.pkl"
            if p.exists():
                with p.open("rb") as fh:
                    data[n] = pickle.load(fh)
                xyz[n] = next(r["truth"] for r in data[n].values() if "truth" in r)
                lat, _, up = step.spp.receiver_frame(xyz[n])
                lon = math.atan2(xyz[n][1], xyz[n][0])
                north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
                east = np.array([-math.sin(lon), math.cos(lon), 0.0])
                enu_axes[n] = (north, east, up)
        grid = step._grid_for_day(doy, step._sp3(doy), step._clk(doy))
        starts = {}
        for n in data:
            starts[n] = step._blind_init_pos(xyz[n], step.BLIND_OFFSET_KM, rng)
            step._blind_init_positions(xyz[n], step.BLIND_OFFSET_KM, step.MULTISTART_N, rng)

        def get_obs_and_clk(n, rec, t, zwd_fix):
            obs_adj = {}
            north, east, up = enu_axes[n]
            typ, dneu = rx_ant.get(n, (None, np.zeros(3)))
            vals, wts = [], []
            for prn, p_if in rec["raw_obs"].items():
                p_pred, los, wet_m, el_deg, ok = step.spp.pseudorange_model(xyz[n], prn, grid, float(t))
                if not ok or el_deg < step.ELEV_MASK:
                    continue
                p_clean = p_if
                if use_atx:
                    sin_nad = (6371000.0 / 26560000.0) * math.cos(math.radians(el_deg))
                    cos_nad = math.sqrt(max(0.0, 1.0 - sin_nad * sin_nad))
                    dant = 0.0
                    if typ:
                        e_neu = np.array([np.dot(los, north), np.dot(los, east), np.dot(los, up)])
                        d_rx = s68.pcv_correction(atx_rx, typ, dneu, e_neu, 90.0 - el_deg)
                        if d_rx is not None:
                            dant = d_rx
                    p_clean = p_if - dant + sat_pco_z.get(prn, 0.0) * cos_nad
                obs_adj[prn] = p_clean
                vals.append(p_clean - p_pred - wet_m * zwd_fix)
                wts.append(math.sin(math.radians(el_deg)) ** 2)
            return obs_adj, (float(np.average(vals, weights=wts)) if vals else np.nan)

        for origin in (2700, 45900):
            models, pre_ar1_var = {}, {}
            for n, records in data.items():
                times = np.array(sorted(t for t in records if isinstance(t, (int, np.integer)) and origin - 3600 <= t < origin))
                if len(times) < 20:
                    continue
                zwd = float(np.median([records[t]["zwd"] for t in times if t >= origin - 1800]))
                clks = np.array([get_obs_and_clk(n, records[t], t, zwd)[1] for t in times])
                if not np.isfinite(clks).all():
                    continue
                fit = step._causal_fit(times, clks, origin)
                if fit is None or fit["clock_unreliable_causal"]:
                    continue
                pre = times[times >= origin - 1800]
                if len(pre) < 6:
                    continue
                model = step._recent_clock_model(fit, pre)
                history = fit["hist_dejump"][-len(pre):]
                r = history - np.array([step._recent_clock_predict(model, t) for t in pre])
                x = r - r.mean()
                phi = float(np.clip(x[1:] @ x[:-1] / (x[:-1] @ x[:-1] + 1e-9), -0.999, 0.999))
                k15 = min(30, len(r) - 3)
                e15 = r[k15:] - (r.mean() + (r[:-k15] - r.mean()) * (phi ** k15))
                pre_ar1_var[n] = float(np.mean(e15 ** 2))
                models[n] = (fit, model, float(r.mean()), float(r[-1]), phi, int(pre[-1]), zwd)

            innov_hist = {n: [] for n in models}
            for t in range(origin, origin + horizon_s, 60):
                obs_t, residual, ar1_pred, pers_pred = {}, {}, {}, {}
                for n, (f, m, avg, last, phi, anc, zwd) in models.items():
                    if t not in data[n]:
                        continue
                    oa, cv = get_obs_and_clk(n, data[n][t], t, zwd)
                    if not np.isfinite(cv):
                        continue
                    obs_t[n] = oa
                    b = step._recent_clock_predict_raw(f, m, t)
                    res_v = cv - b
                    residual[n] = (b, res_v)
                    pers_pred[n] = last
                    ar_v = avg + (last - avg) * (phi ** int((t - anc) / 30))
                    ar1_pred[n] = ar_v
                    innov_hist[n].append(res_v - ar_v)
                    if len(innov_hist[n]) > 5:
                        innov_hist[n] = innov_hist[n][-5:]
                if (t - origin) % 300 != 0:
                    continue
                for n in obs_t:
                    refs = [q for q in obs_t if q != n and len(innov_hist[q]) >= 1]
                    if len(obs_t[n]) < 8 or len(refs) < 6:
                        continue
                    rx = [xyz[q] for q in refs]
                    rv = np.array([residual[q][1] for q in refs])
                    dv_smooth = np.array([float(np.mean(innov_hist[q])) for q in refs])
                    k_lev = step._krige_phase_gram(xyz[n], rx, rv, refs, n, prior, lam=4200.0, nug=0.35)[0]
                    k_inn = step._krige_phase_gram(xyz[n], rx, dv_smooth, refs, n, prior, lam=4200.0, nug=0.35)[0]
                    v_pre = pre_ar1_var[n]
                    alpha_g = v_pre / (v_pre + 0.12)
                    b_n, true_r = residual[n]
                    zwd_n = models[n][-1]
                    cands = {
                        "pers": pers_pred[n],
                        "ar1": ar1_pred[n],
                        "phase_level": k_lev,
                        "phase_ar1_innov": ar1_pred[n] + k_inn,
                        "phase_ar1_gated": ar1_pred[n] + alpha_g * k_inn,
                    }
                    sols = {}
                    for arm, cp in cands.items():
                        sol = step.spp.solve_spp_nonlinear(
                            list(obs_t[n].items()), grid, float(t), starts[n],
                            clock=b_n + cp, clock_sigma=3.0, zwd=zwd_n, k=3,
                            elev_mask=step.ELEV_MASK, pdop_max=step.PDOP_MAX,
                        )
                        if sol is not None:
                            sols[arm] = (cp - true_r, float(np.linalg.norm(sol[0] - xyz[n])))
                    if len(sols) == len(cands):
                        is_q = osc_map.get(n) == "quartz"
                        for arm, (ce, pe) in sols.items():
                            res_clk[arm].append(ce)
                            res_pos[arm].append(pe)
                            if is_q:
                                res_pos_q[arm].append(pe)

    return {
        "use_antex_pco_pcv": use_atx,
        "horizon_s": horizon_s,
        "n_common_all": len(res_pos["pers"]),
        "n_common_quartz": len(res_pos_q["pers"]),
        "arms": {
            arm: {
                "clock_rms_m": float(np.sqrt(np.mean(np.square(res_clk[arm])))),
                "pos_3d_rms_m": float(np.sqrt(np.mean(np.square(res_pos[arm])))),
                "quartz_pos_3d_rms_m": float(np.sqrt(np.mean(np.square(res_pos_q[arm])))) if res_pos_q[arm] else None,
            }
            for arm in arms_list
        },
    }


def main():
    osc_map = s65.oscillator_map()
    atx_rx = s68.load_atx()
    sat_pco_z = load_active_gps_sat_pco_z()
    rx_ant = load_rx_antennas()
    out = {
        "status": "exploratory, same 2024 DOY 100-106 development days (5-min grid sampling)",
        "n_active_gps_sat_pco": len(sat_pco_z),
        "gps_sat_if_pco_z_range_m": [float(min(sat_pco_z.values())), float(max(sat_pco_z.values()))],
        "no_antex_1h": evaluate_config(False, 3600, sat_pco_z, rx_ant, atx_rx, osc_map),
        "antex_1h": evaluate_config(True, 3600, sat_pco_z, rx_ant, atx_rx, osc_map),
        "antex_4h": evaluate_config(True, 14400, sat_pco_z, rx_ant, atx_rx, osc_map),
    }
    out_path = step.OUT / "step_48_antex_innovation_audit.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
