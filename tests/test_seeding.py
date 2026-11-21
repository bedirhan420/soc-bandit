import numpy as np

from socbandit.core.seeding import SeedManager


def test_same_seed_same_stream():
    a = SeedManager(7).generator("network").random(5)
    b = SeedManager(7).generator("network").random(5)
    assert np.allclose(a, b)


def test_streams_are_independent_and_seed_sensitive():
    sm = SeedManager(7)
    assert not np.allclose(sm.generator("network").random(5), sm.generator("catalog").random(5))
    assert not np.allclose(SeedManager(7).generator("x").random(5), SeedManager(8).generator("x").random(5))
