"""Checks that the sampler reproduces the analytic pointer statistics."""

import numpy as np
import pytest

from weak_values import WeakMeasurement, amplitudes_for_weak_value


@pytest.mark.parametrize("A_w", [1.0, 10.0, 100.0, -50.0])
def test_amplitudes_give_target_weak_value(A_w):
    c_p, c_m = amplitudes_for_weak_value(A_w)
    assert np.isclose((c_p - c_m) / (c_p + c_m), A_w)


def test_wavefunction_normalisation_matches_postselection_probability():
    wm = WeakMeasurement(A_w=100.0, Delta=50.0)
    q = np.linspace(-500, 500, 400_001)
    assert np.isclose(
        np.trapezoid(wm.pointer_density(q), q),
        wm.postselection_probability(),
        rtol=1e-6,
    )


def test_exact_shift_tends_to_weak_value_for_large_delta():
    assert np.isclose(WeakMeasurement(A_w=100.0, Delta=1e5).exact_mean_shift(), 100.0,
                      rtol=1e-3)


def test_shift_falls_short_when_validity_condition_violated():
    """Delta << |A_w| must NOT reproduce the weak value."""
    assert WeakMeasurement(A_w=100.0, Delta=20.0).exact_mean_shift() < 20.0


def test_sampler_reproduces_exact_mean():
    wm = WeakMeasurement(A_w=100.0, Delta=1000.0)
    q = wm.sample(500_000, np.random.default_rng(0))
    sem = q.std(ddof=1) / np.sqrt(len(q))
    assert abs(q.mean() - wm.exact_mean_shift()) < 4 * sem


def test_sampled_width_matches_pointer_width():
    wm = WeakMeasurement(A_w=100.0, Delta=1000.0)
    q = wm.sample(500_000, np.random.default_rng(3))
    assert np.isclose(q.std(), 1000.0, rtol=0.02)
