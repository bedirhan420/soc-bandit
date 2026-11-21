import numpy as np
import pytest

from socbandit.analysis.stats import cliffs_delta, cohens_dz, holm_adjust, mean_ci


def test_mean_ci_contains_mean():
    m, lo, hi = mean_ci(np.arange(30, dtype=float))
    assert lo < m < hi


def test_holm_monotone_and_bounded():
    adj = holm_adjust(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and adj.max() <= 1.0


def test_effect_sizes_sign():
    a, b = np.array([3.0, 4.0, 5.0]), np.array([1.0, 2.0, 2.5])
    assert cliffs_delta(a, b) == pytest.approx(1.0)
    assert cohens_dz(a, b) > 0
