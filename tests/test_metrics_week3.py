"""Hafta 3 metrikleri: sentetik StepInfo dizileriyle elle hesaplanabilir beklentiler."""
import numpy as np
import pytest

from socbandit.core.types import StepInfo
from socbandit.metrics.collectors import ColdStartCurve, ExposureDiversity, TargetExposure, WindowedCTR


def info(t, rewards, *, bot=False, cold=False, k=0, slate=(0, 1), hits=0):
    slate = np.asarray(slate, dtype=np.int64)
    return StepInfo(round_idx=t, user_id=0, is_bot=bot, is_cold_user=cold, user_interaction_idx=k,
                    slate=slate, slate_vectors=np.eye(2),
                    rewards=np.asarray(rewards, dtype=float), expected_rewards=np.zeros(len(slate)),
                    optimal_expected=0.0, target_hits=hits)


def test_windowed_ctr_values_and_bot_exclusion():
    m = WindowedCTR(window=2)
    m.reset(4)
    for t, r in enumerate([[1, 1], [0, 0], [1, 0], [0, 0]]):
        m.on_step(info(t, r))
    m.on_step(info(3, [1, 1], bot=True))          # bot sayılmamalı
    out = m.result()
    assert out["ctr_overall"] == pytest.approx(3 / 8)
    assert out["ctr_curve"][1] == pytest.approx(2 / 4) and out["ctr_curve"][3] == pytest.approx(1 / 4)
    assert out["ctr_final"] == pytest.approx(0.0)


def test_cold_start_curve_splits_cold_and_warm():
    m = ColdStartCurve(max_interactions=3)
    m.reset(10)
    m.on_step(info(0, [1, 1], cold=True, k=0))
    m.on_step(info(1, [0, 0], cold=True, k=1))
    m.on_step(info(2, [1, 0], cold=False, k=0))
    m.on_step(info(3, [1, 1], cold=True, k=5))     # max_interactions dışı -> yok sayılır
    m.on_step(info(4, [1, 1], cold=True, k=0, bot=True))
    out = m.result()
    assert out["cold_ctr_curve"][0] == 1.0 and out["cold_ctr_curve"][1] == 0.0 and np.isnan(out["cold_ctr_curve"][2])
    assert out["warm_ctr_curve"][0] == 0.5
    assert out["cold_auc"] == pytest.approx(0.5)


def test_exposure_diversity_extremes():
    m = ExposureDiversity(n_items=4)
    m.reset(10)
    for t in range(4):
        m.on_step(info(t, [0, 0], slate=(0, 1)))
    skewed = m.result()
    m.reset(10)
    for t, slate in enumerate([(0, 1), (2, 3), (0, 1), (2, 3)]):
        m.on_step(info(t, [0, 0], slate=slate))
    uniform = m.result()
    assert uniform["one_minus_gini"] > skewed["one_minus_gini"]
    assert uniform["ild_mean"] == pytest.approx(1.0)          # e1,e2 dik -> ILD = 1


def test_target_exposure_ignores_bots():
    m = TargetExposure()
    m.reset(5)
    m.on_step(info(0, [0, 0], hits=1))
    m.on_step(info(1, [0, 0], hits=0))
    m.on_step(info(2, [0, 0], hits=2, bot=True))
    assert m.result()["target_exposure"] == pytest.approx(1 / 4)
