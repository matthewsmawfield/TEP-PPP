#!/usr/bin/env python3
"""Regression tests for the corrected Step 181d cross-campaign optical-clock hardening output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "outputs" / "step_181d_frozen_optical_hardening.json"


@pytest.fixture(scope="module")
def result():
    if not OUT.exists():
        pytest.skip("Step 181d output has not been generated")
    return json.loads(OUT.read_text())


def test_archive_checksums_and_clean_runtime(result):
    assert result["inputs"]["archive_hashes"]["rocit_2022_zip_md5"] == "4ae290f559c90b462991286c933a1147"
    assert result["inputs"]["archive_hashes"]["campaign_2023_zip_md5"] == "d72833aa30a5f43f500ca111329bf412"
    assert not result["runtime_environment"]["numpy_version"].startswith("2.1.")


def test_antiphase_canonical_500uHz_replicates_out_of_sample_in_2022(result):
    can = result["antiphase"]["canonical_sub_mhz_500uHz"]
    assert can["2023"]["observed"]["n_windows"] == 45
    assert can["2023"]["observed"]["mean_pa"] == pytest.approx(-0.2917, abs=5e-4)
    assert can["2022"]["observed"]["n_windows"] == 49
    assert can["2022"]["observed"]["mean_pa"] == pytest.approx(-0.2386, abs=5e-4)
    assert can["2022"]["window_shuffle_null"]["p_two_sided_empirical"] < 0.025
    assert can["2022"]["within_window_roll_null"]["p_two_sided_empirical"] < 0.025
    assert can["2022"]["phase_scramble_null"]["p_two_sided_empirical"] < 0.025
    syn = can["cross_campaign_synthesis"]
    assert syn["cochran_heterogeneity_p"] > 0.50
    assert syn["pooled_windows"]["n_windows"] == 94
    assert syn["pooled_windows"]["p_two_sided_normal"] < 5e-4


def test_non_interleaved_2023_tau_dl_scaling_strengthens_under_hac_and_compression(result):
    s23 = result["tau_dl_frozen_cross_campaign"]["summaries"]["2023_non_interleaved_8pairs_primary"]
    assert s23["n_links_used"] == 8
    assert s23["remote_over_colocated_mean_ratio"] > 4.0
    for sc in ("100s", "60s", "100s_HAC_NW", "300s", "600s"):
        sp = s23["by_uncertainty_scale"][sc]["spearman_all_links"]
        assert sp["rho"] > 0.75
        assert sp["p"] < 0.025
    assert s23["by_uncertainty_scale"]["100s_HAC_NW"]["spearman_all_links"]["p"] < 0.01


def test_fourclock_simultaneous_cancellation_passes_jackknife_and_moving_block_bootstrap(result):
    fc = result["tau_dl_frozen_cross_campaign"]["fourclock_cancellation_hardened"]
    sim = fc["simultaneous_common_epoch_exact_cancellation"]
    assert sim["n_common_days_ge_1h"] == 10
    assert sim["delete_one_day_jackknife"]["all_positive"] is True
    mbb2 = sim["circular_moving_block_bootstrap"]["block_2d"]
    assert mbb2["q025"] > 0.0
    assert mbb2["frac_positive"] > 0.95
    assert fc["union_38day_unbiased_multiplicity_dl"]["delete_one_day_jackknife"]["all_positive"] is True


def test_homonuclear_705km_joint_shared_day_wcb_and_0km_null_controls(result):
    jhw = result["joint_shared_day_homonuclear_705km_wcb"]
    for design in ("5tide", "4tide_rayleigh_resolved_noN2", "2param_M2"):
        assert jhw[design]["p_joint_sum_wald_shared_day_wcb"] < 0.05
        assert jhw[design]["p_joint_fisher_dependence_calibrated_shared_day_wcb"] < 0.05
    ctrl = result["tidal"]["2023"]["_summary_colocated_null_controls_m2_wcb_daily_demeaned_4tide_rayleigh_resolved"]
    assert ctrl["all_null_p_gt_0p05"] is True


def test_colored_noise_200surrogate_localisation_null(result):
    loc = result["colored_noise_localisation_null"]
    if loc is None:
        pytest.skip("Contemporaneous GNSS archive not present locally")
    assert loc["n_colored_surrogates"] == 200
    assert loc["joint_max_error_colored_null_min_km"] > loc["joint_max_error_real_km"]
    assert loc["joint_max_error_p_colored_null"] < 0.01
    assert result["n_gates_passed"] == result["n_gates_total"] == 13


def test_nonstub_ge3h_m2_holm_detection_and_apparatus_specificity_null(result):
    s4 = result["tidal"]["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_4tide_ge3h_nonstub"]
    s5 = result["tidal"]["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_5tide_ge3h_nonstub"]
    assert s4["min_p_holm_remote"] < 0.01
    assert s5["min_p_holm_remote"] < 0.05
    assert s4["n_holm_detections_lt_0p05"] >= 1
    c4 = result["tidal"]["2023"]["_summary_colocated_null_controls_m2_wcb_daily_demeaned_4tide_ge3h_nonstub"]
    assert c4["all_null_p_gt_0p05"] is True
    spec = result["antiphase"]["apparatus_specificity_separate_clock_null_control"]
    assert spec["2023_W_3h_f_le_500uHz"]["p_two_sided_normal"] > 0.25
    assert spec["2022_W_3h_f_le_500uHz"]["p_two_sided_normal"] > 0.25


def test_same_utc_hour_day_shuffle_and_ge4h_m2_robustness(result):
    can = result["antiphase"]["canonical_sub_mhz_500uHz"]
    assert can["2023"]["same_utc_hour_day_shuffle_null"]["p_two_sided_empirical"] < 0.02
    assert can["2022"]["same_utc_hour_day_shuffle_null"]["p_two_sided_empirical"] < 0.05
    assert sum(can["2023"]["utc_slot_window_counts"].values()) == 45
    assert sum(can["2022"]["utc_slot_window_counts"].values()) == 49
    s4_4h = result["tidal"]["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_4tide_ge4h_nonstub"]
    s5_4h = result["tidal"]["2023"]["_summary_remote_signal_links_m2_wcb_daily_demeaned_5tide_ge4h_nonstub"]
    assert s4_4h["min_p_holm_remote"] < 0.025
    assert s5_4h["min_p_holm_remote"] < 0.01
    ppc = result["antiphase"]["pooled_and_paired_controls"]
    assert ppc["pooled"]["draws"] == 49999
    assert ppc["pooled"]["windows"] == 94
    assert ppc["pooled"]["same_slot_p"] < 0.002
    assert ppc["pooled"]["day_sign_flip_p"] < 0.003
    assert "paired_day_sign_flip_p" in ppc["2023"]
    assert "paired_day_sign_flip_p" in ppc["2022"]
    fs = ppc["full_sample_apparatus_contrast"]
    assert fs["n_ion_windows"] == 94
    assert fs["n_control_windows"] == 83
    assert fs["n_utc_dates"] == 30
    assert fs["ion_minus_control_pa"] == pytest.approx(-0.3022, abs=1e-3)
    assert fs["p_date_clustered_two_sided"] < 0.01
    assert fs["ci95_date_clustered"][1] < 0.0


def test_step181e_matched_domain_optical_localisation():
    s181e_path = ROOT / "results" / "outputs" / "step_181e_matched_domain_optical_localisation.json"
    assert s181e_path.exists()
    s181e = json.loads(s181e_path.read_text())
    pairs = s181e["pairs"]
    trap = pairs["PTB_Yb1E2_CombYb-PTB_Yb_CombKnoten"]
    assert trap["matched_frequency_ionofree"]["surface_error_km"] == pytest.approx(989.4, abs=1.0)
    assert trap["matched_frequency_precise"]["surface_error_km"] == pytest.approx(993.9, abs=1.0)
    assert trap["matched_phase_ionofree"]["surface_error_km"] == pytest.approx(609.5, abs=1.0)
    assert trap["matched_phase_precise"]["surface_error_km"] == pytest.approx(665.3, abs=1.0)
    assert trap["matched_phase_precise"]["even_modes_error_km"] == pytest.approx(145.1, abs=1.0)
    assert trap["matched_phase_precise"]["odd_modes_error_km"] == pytest.approx(1647.1, abs=1.0)
    ctrl = pairs["PTB_Yb_CombKnoten-PTB_Sr3_CombKnoten"]
    assert ctrl["matched_frequency_precise"]["surface_error_km"] == pytest.approx(1065.9, abs=1.0)
    assert ctrl["matched_phase_ionofree"]["surface_error_km"] == pytest.approx(1429.9, abs=1.0)
    assert ctrl["matched_phase_precise"]["surface_error_km"] == pytest.approx(1174.7, abs=1.0)
    npl = pairs["NPL_YbE3-NPL_Sr1"]
    assert npl["matched_frequency_ionofree"]["surface_error_km"] == pytest.approx(323.5, abs=1.0)
    assert npl["matched_phase_ionofree"]["surface_error_km"] > 10000.0
