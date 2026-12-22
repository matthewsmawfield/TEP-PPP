"""Regression tests for Step 79c vector-area synchronization holonomy estimator.

Verifies:
  1. All JSON values are strictly finite (no NaN/Inf).
  2. Degree-converted azimuth binning populates >= 10 of 12 horizon sectors on
     every pair (catching the radians-vs-degrees binning bug that collapsed
     azimuths into only 2 bins [0, 11]).
  3. Post-fit dual-frequency carrier-phase double-difference RMS is < 12 mm on
     all pairs (catching unmodelled RINEX header coordinate offsets, inverted
     RTKLIB PCO/PCV signs, or missing two-station hydrostatic troposphere).
  4. End-to-end raw-DD synthetic injection (prior to cycle-slip segmentation,
     median ambiguity removal, outlier clipping, and FWL projection) achieves
     >= 0.70 magnitude recovery on all powered test baselines and in the joint
     3D network solve.
  5. Full 10x10 block-coupled network covariance (explicitly capturing shared
     station BRUX across BRUX-REDU, BRUX-DLF1, BRUX-WSRT), 7-day daily block
     covariance, and receiver-disjoint 3-pair subsets are present and strictly
     gate the common-flux verdict.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "outputs" / "step_79c_vector_area_holonomy.json"


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_step_79c_geodesy_azimuth_e2e_injection_and_covariance_gates():
    assert OUT.exists(), f"Missing {OUT}"
    data = json.loads(OUT.read_text())
    _assert_all_finite(data)

    pairs = data["pairs"]
    assert len(pairs) == 8

    for p in pairs:
        # Guard against radians-vs-degrees azimuth binning bug (which gave 2 bins)
        assert p["n_occupied_az_bins_A"] >= 10, f"{p['pair']} A az bins: {p['occupied_az_bins_A']}"
        assert p["n_occupied_az_bins_B"] >= 10, f"{p['pair']} B az bins: {p['occupied_az_bins_B']}"
        # Guard against unmodelled coordinate / PCO sign / hydrostatic tropo errors
        assert p["post_fit_rms_mm"] < 12.0, f"{p['pair']} high carrier-phase RMS: {p['post_fit_rms_mm']} mm"
        if p["baseline_km"] > 10.0:
            assert 0.05 < p["leverage_total"] < 0.5, f"Unexpected leverage on {p['pair']}: {p['leverage_total']}"
            e2e = p["injection_recovery_end_to_end"]
            for amp_key in ("1e-14", "3e-14", "1e-13"):
                assert amp_key in e2e
                assert 0.70 <= e2e[amp_key]["magnitude_recovery"] <= 1.05, (
                    f"{p['pair']} end-to-end recovery out of range at {amp_key}: {e2e[amp_key]}"
                )

    v = data["verdict"]
    j = v["joint_network_fit"]
    assert j is not None

    gof = j["goodness_of_fit"]
    cs = j["consistency_summary"]
    lopo = j["leave_one_pair_out"]

    assert gof["dof"] == 2 * v["n_test_pairs"] - 3
    assert gof["chi2_gls_full_cov"] is not None and gof["chi2_gls_full_cov"] >= 0.0
    assert gof["chi2_gls_day_block"] is not None and gof["chi2_gls_day_block"] >= 0.0
    assert j["shared_station_cross_correlation_max"] > 0.1
    assert len(j["receiver_disjoint_subsets"]) == 3
    assert j["end_to_end_network_injection"]["3e-14"]["magnitude_recovery"] >= 0.95
    assert len(j["grid_resolution_sweep"]) == 3
    assert 0.0 < v["F_upper_bound_95_m^-1"] < 1.0e-13
    assert 0.0 < v["F_eci_upper_bound_95_m^-1"] < 5.0e-14
    assert len(lopo) == v["n_test_pairs"]
    assert cs["n_consistent"] + cs["n_contradicting"] == cs["n_total"]

    # 3D transfer matrix near-identity verification (direct joint Schur M_P solver)
    tm = j["transfer_matrix_3d"]
    assert len(tm["singular_values"]) == 3
    assert all(0.95 <= sv <= 1.05 for sv in tm["singular_values"]), tm
    assert tm["max_axis_angle_error_deg"] < 2.0, tm

    # Automated-verdict detection power sweep (1,000 trials/tier) + mixed-effects + coverage
    sweep = {row["injected_amplitude_m^-1"]: row for row in j["detection_power_sweep"]}
    assert sweep[0.0]["n_trials"] >= 1000
    assert sweep[0.0]["synthetic_noise_detection_rate"] < 0.03
    assert sweep[1e-14]["synthetic_noise_detection_rate"] >= 0.95
    assert sweep[3e-14]["synthetic_noise_detection_rate"] >= 0.95
    assert sweep[3e-14]["real_residual_mixed_effects_detection_rate"] >= 0.90
    assert j["mixed_effects_model"]["tau_site_m^-1"] > 0.0
    assert j["upper_bound_coverage"]["coverage_at_2e-14_rms_sigma"] >= 0.95

    # Covariance rank diagnostics (7-day raw sample cov is rank-deficient <= 6; shrunk & arc-roll are full rank 10)
    cd = j["covariance_diagnostics"]
    assert cd["synchronized_10x10_arc_roll"]["numerical_rank"] == 10
    assert cd["daily_7day_raw_unregularised"]["numerical_rank"] <= 6
    assert cd["daily_7day_50pct_block_shrunk"]["numerical_rank"] == 10

    # Complete BRUX exclusion and ECI frame directional diagnostics verification
    assert j["brux_excluded_network"]["pairs"] == ["PADO-VEN1", "GRAS-IENG"]
    assert j["brux_excluded_network"]["dof"] == 1
    eci = j["inertial_eci_frame"]
    assert len(eci["grid_sweep"]) == 3
    assert "daily_directional_clustering" in eci
    assert "p_rayleigh_geometry" in eci["daily_directional_clustering"]
    assert 35.0 <= eci["physical_axis_angles_deg"]["Sun_DOY100_106_mean"]["unsigned_axis_angle_deg"] <= 42.0
    assert eci["brux_removal_geometry_loss_sim"]["n_trials"] == 1000
    assert eci["eci_mixed_effects_model"]["dof"] == 12
    assert eci["eci_mixed_effects_model"]["zero_flux_fpr_at_3sigma_wald"] < 0.02

    if gof["p_gof_primary"] <= 0.01 or cs["n_contradicting"] >= cs["n_consistent"]:
        assert v["common_vector_consistent"] is False
        assert cs["common_vector_consistent"] is False
        assert v["conclusion"] != "COHERENT COMMON NETWORK FLUX DETECTED"
        assert v["conclusion"] != "JOINT NETWORK FLUX DETECTED"
