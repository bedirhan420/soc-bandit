import numpy as np
import pytest

from socbandit.metrics.functional import gini, intra_list_diversity, one_minus_gini, shannon_entropy


def test_gini_extremes():
    assert gini(np.array([1, 1, 1, 1])) == pytest.approx(0.0)
    assert gini(np.array([0, 0, 0, 1])) == pytest.approx(0.75)   # (n-1)/n
    assert one_minus_gini(np.array([2, 2])) == pytest.approx(1.0)


def test_ild():
    same = np.array([[1.0, 0.0], [1.0, 0.0]])
    ortho = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert intra_list_diversity(same) == pytest.approx(0.0)
    assert intra_list_diversity(ortho) == pytest.approx(1.0)
    assert intra_list_diversity(same[:1]) == 0.0


def test_entropy():
    assert shannon_entropy(np.array([1, 1])) == pytest.approx(np.log(2))
