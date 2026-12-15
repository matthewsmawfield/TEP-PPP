"""Regression tests for Step 79c vector-area holonomy common-flux verdict.

Ensures that a large pooled joint-norm z-score cannot trigger a
'JOINT NETWORK FLUX DETECTED' verdict when per-pair transverse vectors
contradict a single common 3-vector under covariance goodness-of-fit and
leave-one-pair-out prediction.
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


def test_step_79c_json_is_strict_and_covariance_gated():
    assert OUT.exists(), f"Missing {OUT}"
    data = json.loads(OUT.read_text())
    _assert_all_finite(data)

    v = data["verdict"]
    j = v["joint_network_fit"]
    assert j is not None

    gof = j["goodness_of_fit"]
    cs = j["consistency_summary"]
    lopo = j["leave_one_pair_out"]

    assert gof["dof"] == 2 * v["n_test_pairs"] - 3
    assert gof["chi2_gls_empirical"] is not None and gof["chi2_gls_empirical"] >= 0.0
    assert gof["p_gls_empirical"] is not None
    assert len(lopo) == v["n_test_pairs"]
    assert cs["n_consistent"] + cs["n_contradicting"] == cs["n_total"]

    # If goodness-of-fit rejects a common vector or majority contradict,
    # verdict MUST NOT claim a coherent common network flux.
    if gof["p_gof_primary"] <= 0.01 or cs["n_contradicting"] >= cs["n_consistent"]:
        assert v["common_vector_consistent"] is False
        assert cs["common_vector_consistent"] is False
        assert "REJECTED" in v["conclusion"]
        assert v["conclusion"] != "JOINT NETWORK FLUX DETECTED"
