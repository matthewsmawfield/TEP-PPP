"""Regression checks for the sidereal timing and null calibration controls."""

import importlib.util
from pathlib import Path

import numpy as np

STEP = Path(__file__).resolve().parents[1] / "scripts/steps/step_137_aperture_synthesis.py"
SPEC = importlib.util.spec_from_file_location("step_137", STEP)
step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step)


def test_sidereal_fold_keeps_the_observing_day():
    # The same UTC time on different days has the same solar phase but
    # different sidereal phase.
    phases = step.fold_phases([21600, 21600], [36, 216])

    np.testing.assert_allclose(phases["solar"], [0.25, 0.25])
    np.testing.assert_allclose(phases["sidereal"], [0.10, 0.60])


def test_no_permutation_exceedances_has_a_finite_tail_probability():
    assert step.empirical_tail_probability(0.5, np.zeros(100)) == 1 / 101


def test_gaussian_likelihood_uses_the_same_normalization_as_the_null():
    rng = np.random.default_rng(4)
    baseline = np.linspace(100, 8000, 1000)
    observed = 0.07 * np.exp(-baseline / 3700) + rng.normal(0, 0.1, 1000)

    amplitude, scale, _, fitted_log_likelihood = step.fit_exp(baseline, observed)
    residual = observed - amplitude * np.exp(-baseline / scale)
    sigma = residual.std() + 1e-12
    expected = -0.5 * np.sum((residual / sigma) ** 2) - len(residual) * np.log(
        sigma * np.sqrt(2 * np.pi)
    )
    np.testing.assert_allclose(fitted_log_likelihood, expected)
