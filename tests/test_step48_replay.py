"""Step 48 historical evidence and live replay boundaries."""

import ast
import inspect

import numpy as np
import pytest

from scripts import audit_operational_evidence as audit
from scripts.steps import step_48_three_satellite as step
from scripts.steps import step_55_dense_outage_prediction as dense


def test_canonical_is_read_only_for_replays():
    with pytest.raises(ValueError, match="protected"):
        step._output_path(step.CANONICAL_NAME)
    assert step._output_path("trial.json") == step.OUT / "trial.json"


def test_clock_only_cannot_supply_position_evidence():
    with pytest.raises(ValueError, match="k3_L3600"):
        audit._require_position_evidence({"by_k_window": {}})


def test_precise_references_do_not_look_ahead(monkeypatch):
    data = np.array([np.nan, 5., np.nan, 8.])[:, None]
    monkeypatch.setattr(dense, "load_day", lambda _: (
        ["TEST"], np.arange(4) * 300., data, None))
    before = step._load_precise_clocks_for_day(100, ["TEST"])["TEST"]
    assert 270 not in before
    assert before[870]["clk_precise_raw"] == 5.
    assert before[900]["clk_precise_raw"] == 8.
    data[3, 0] = 500.
    after = step._load_precise_clocks_for_day(100, ["TEST"])["TEST"]
    assert all(before[t] == after[t] for t in before if t < 900)


def test_receiver_forecast_ignores_outage_steps():
    t = np.arange(120) * 30.
    x = t * 0.01 + np.sin(t / 60.)
    def predict(raw):
        fit = step._causal_fit(t, raw, t[60])
        model = step._recent_clock_model(fit, t[:60])
        return step._recent_clock_predict_raw(fit, model, t[90])
    expected = predict(x)
    x[65:] += 299792.458
    assert predict(x) == expected


def test_every_clock_source_has_a_position_accumulator():
    tree = ast.parse(inspect.getsource(step._accumulate_day))
    sources = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", None) == "clk_src")
    assert {k.value for k in sources.keys} <= set(step.METHODS)


def test_checkpoint_changes_with_integrity_and_exploratory_options(monkeypatch):
    original = step._config_fingerprint()
    monkeypatch.setattr(step, "INTEGRITY_THRESHOLD_MULT", 42.)
    changed = step._config_fingerprint()
    assert changed != original
    monkeypatch.setattr(step, "EXPLORATORY_ASTRONOMY", not step.EXPLORATORY_ASTRONOMY)
    assert step._config_fingerprint() != changed


def test_legacy_export_is_corrected_only_on_exact_hash_match(tmp_path, monkeypatch):
    import hashlib
    from scripts.lib import tep_data as td

    path = tmp_path / "BRUX_2024100.npz"
    path.write_bytes(b"verified legacy archive")
    key = f"{tmp_path.name}/{path.name}"
    monkeypatch.setitem(td._LEGACY, key, hashlib.sha256(path.read_bytes()).hexdigest())
    original_ns = np.array([195., -30., np.nan])
    np.testing.assert_allclose(td._clock_ns(path, original_ns * 3.33564095), original_ns)
    path.write_bytes(b"regenerated archive in native ns")
    np.testing.assert_allclose(td._clock_ns(path, original_ns), original_ns)


def test_dense_dates_never_replicate_days():
    from scripts.lib import tep_data as td
    assert td.sample_dates(["2024100", "2024099", "2024100"], 90) == ["2024099", "2024100"]
    with pytest.raises(ValueError):
        td.sample_dates([], 90)


def test_reference_change_uses_only_observed_interval_overlap(monkeypatch):
    series = np.array([0., 10., 40., np.nan])[:, None]
    monkeypatch.setattr(dense, "load_day", lambda _: (
        ["TEST"], np.arange(4)*300., series, None))
    clocks = step._load_precise_clocks_for_day(100, ["TEST"])["TEST"]
    assert step._precise_increment(clocks, 270, 270) == 0.
    assert step._precise_increment(clocks, 270, 300) == pytest.approx(1.)
    assert step._precise_increment(clocks, 270, 570) == pytest.approx(1.)
    assert step._precise_increment(clocks, 270, 600) == pytest.approx(31.)
    assert np.isnan(step._precise_increment(clocks, 270, 900))
    assert step._precise_increment(clocks, 300, 600) == pytest.approx(30.)


def test_neighbor_indices_refer_to_original_array_after_screening():
    t = np.linspace(.01, .09, 9)
    xyz = np.column_stack((np.cos(t), np.sin(t), np.zeros(9))) * 6371000.
    values = np.arange(9, dtype=float)
    values[1] = 10000.
    target = np.array([6371000., 0., 0.])
    _, idx, dist = step._krige(target, xyz, values)
    assert list(idx) == [0, 2, 3, 4, 5, 6, 7, 8]
    np.testing.assert_allclose(dist, [step._greatcircle(target, xyz[i]) for i in idx])
    names = list("ABCDEFGHI")
    gram = {"gram": np.eye(9), "name_to_idx": {n: i for i, n in enumerate("ABCEFGHIT")}}
    _, idx, _ = step._krige_phase_gram(target, xyz, values, names, "T", gram)
    assert list(idx) == [0, 2, 4, 5, 6, 7, 8]


def test_blind_dispatch_includes_both_wide_arms():
    for method in ("tep_blind_phase_wide", "tep_blind_phase_wide_s56", "blind_ar1"):
        assert method in step.METHODS and step._is_blind_method(method)
    assert not step._is_blind_method("tep_phase_gram")


def test_archive_change_invalidates_checkpoint(tmp_path, monkeypatch):
    from scripts.lib import tep_data as td
    monkeypatch.setitem(td._PRODUCT_DIRS, "precise", [tmp_path])
    path = tmp_path / "TEST_2024099.npz"
    path.write_bytes(b"previous day")
    before = step._config_fingerprint()
    path.write_bytes(b"new previous day")
    assert step._config_fingerprint() != before


def test_filtered_clock_is_independent_of_later_steps():
    def filtered(x):
        records = step._detrend_and_dejump({30*i: {"clk": float(v)} for i, v in enumerate(x)})
        return np.array([[records[30*i][k] for k in ("clk_bl", "clk_bl_wide", "clk_dejump")]
                         for i in range(60)])
    x = np.sin(np.arange(120)/10.)
    expected = filtered(x[:60])
    x[65:] += 299792.458
    x[95:] += 2.5e4
    np.testing.assert_allclose(filtered(x), expected)


def test_cv_geometry_cache_matches_individual_solves():
    rng = np.random.default_rng(113)
    positions = np.arange(9.) * 100.
    rr = abs(positions[:, None] - positions)
    dt = positions + 60.
    y = rng.normal(size=(25, 9))
    for _ in range(2):
        x = rng.normal(size=25)
        bank = [dense._solve_weights(rr, dt, *params) for params in dense.CV_KERNELS]
        best = np.argmin([np.mean((x-y@w)**2) for w in bank])
        weights, params = dense._causal_spatial_weights(y, x, rr, dt)
        np.testing.assert_allclose(weights, bank[best])
        assert params == dense.CV_KERNELS[best]
