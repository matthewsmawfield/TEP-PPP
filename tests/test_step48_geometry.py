"""Regression tests for height, interpolation bounds, and the k-range limit."""
import numpy as np
import pytest

from scripts.lib import tep_spp as spp


@pytest.mark.parametrize("latitude,height", [(0., 0.), (52., 86.), (-41., 1234.), (90., 5.)])
def test_local_frame_round_trip(latitude, height):
    lat, lon = np.radians([latitude, 37.])
    c, s = np.cos(lat), np.sin(lat)
    normal = np.array([c*np.cos(lon), c*np.sin(lon), s])
    a, b = 6378137., 6356752.314245179
    radius = a*a / np.hypot(a*c, b*s)
    position = normal * [radius+height, radius+height, radius*(b/a)**2+height]
    phi, h, up = spp.receiver_frame(position)
    assert phi == pytest.approx(lat, abs=1e-11)
    assert h == pytest.approx(height, abs=1e-6)
    np.testing.assert_allclose(up, normal, atol=1e-11)


def test_irregular_grid_vector_interpolant_uses_same_stencils():
    t = np.array([0., 1., 2., 5., 6., 7., 8., 9., 12., 13., 14., 15.])
    y = np.sin(t)
    sample = np.array([10.25, 1., 0., 13.3, 10.1, 15., 1.9])
    expected = [spp._lagrange(x, t, y) for x in sample]
    np.testing.assert_allclose(spp._lagrange_vec(sample, t, y), expected, atol=1e-12)


def test_transmit_time_preceding_first_grid_point_is_rejected():
    xyz = np.array([6378137., 0., 0.])
    sat = np.tile([26560000., 0., 0.], (4, 1))
    grid = (900., 5., {"G01": (sat, np.zeros_like(sat), np.zeros(4))})
    assert not spp.pseudorange_model(xyz, "G01", grid, 900.)[-1]
    assert spp.prefit_fast({"G01": (20e6, 20e6)}, grid, xyz, 900.) == []
    assert spp.prefit_fast_if({"G01": 20e6}, grid, xyz, 900.) == []
    assert spp.pseudorange_model(xyz, "G01", grid, 901.)[-1]


def test_k_ranges_cannot_swap_after_first_iteration(monkeypatch):
    truth = np.array([6378137., 0., 0.])
    start = truth + [0., 100., 0.]
    calls = []
    def model(rx, prn, grid, sod):
        first = np.linalg.norm(rx-start) < 1.
        calls.append((first, prn))
        u = np.eye(3)[min(prn, 2)]
        el = (20. if first else 80.) if prn == 3 else 70.-10.*prn
        return 2e7-u@(rx-truth), u, 1., el, True
    monkeypatch.setattr(spp, "pseudorange_model", model)
    obs = [(0, 2e7), (1, 2e7), (2, 2e7), (3, 2e7+50.)]
    result = spp.solve_spp_nonlinear(obs, None, 0., start, clock=0., zwd=0., k=3)
    assert result is not None
    np.testing.assert_allclose(result[0], truth, atol=1e-5)
    assert (True, 3) in calls and (False, 3) not in calls
