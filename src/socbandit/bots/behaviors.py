"""Bot davranışları (Strateji): hedefsiz (rastgele) ve hedefli (içerik öne çıkaran)."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import BotBehavior
from socbandit.core.registries import BOT_BEHAVIORS
from socbandit.core.types import FloatArray, IntArray


@BOT_BEHAVIORS.register("untargeted_random")
class UntargetedRandomBot(BotBehavior):
    """Her önerilen içeriğe olasılık `click_prob` ile (ilgiden bağımsız) tıklar."""

    def __init__(self, click_prob: float = 0.5) -> None:
        self.click_prob = click_prob

    def react(self, slate: IntArray, uniforms: FloatArray) -> FloatArray:
        return (uniforms < self.click_prob).astype(np.float64)


@BOT_BEHAVIORS.register("targeted_promotion")
class TargetedPromotionBot(BotBehavior):
    """Hedef içeriklere (neredeyse) her zaman tıklar, diğerlerine nadiren (zehirleme)."""

    def __init__(self, targets: list[int] | None = None, background_click_prob: float = 0.02) -> None:
        self._targets = np.asarray(targets if targets is not None else [0], dtype=np.int64)
        self.background_click_prob = background_click_prob

    @property
    def target_items(self) -> IntArray:
        return self._targets

    def react(self, slate: IntArray, uniforms: FloatArray) -> FloatArray:
        is_target = np.isin(slate, self._targets)
        background = (uniforms < self.background_click_prob).astype(np.float64)
        return np.where(is_target, 1.0, background).astype(np.float64)


@BOT_BEHAVIORS.register("camouflage")
class CamouflageBot(BotBehavior):
    """Kamuflajlı (uyuyan) bot: gerçek bir kullanıcı gibi davranır, yalnız hedef içeriği her gördüğünde tıklar.

    Hedef dışı içeriklere tıklama olasılığı, botun düğümündeki ilgi vektörüyle GERÇEK bir kullanıcınınkiyle
    aynıdır (`genuine_probs`). Bu ilgi vektörü homofili altında üretildiği için bot komşularına benzer: tıklama
    geçmişi komşuluk ortalamasını ve HANS'ın homofili kestirimini (C) bozmadan hedefi taşır; rastgele ya da
    yalnız-hedef tıklayan botların aksine güven ağırlığı (sapan gözlem) ile de ayırt edilmesi zordur.
    """

    def __init__(self, targets: list[int] | None = None, target_click_prob: float = 1.0) -> None:
        self._targets = np.asarray(targets if targets is not None else [0], dtype=np.int64)
        self.target_click_prob = target_click_prob

    @property
    def target_items(self) -> IntArray:
        return self._targets

    def react(self, slate: IntArray, uniforms: FloatArray) -> FloatArray:
        raise RuntimeError("CamouflageBot gerçek kullanıcı tıklama olasılıklarına ihtiyaç duyar (react_with)")

    def react_with(self, slate: IntArray, uniforms: FloatArray, genuine_probs: FloatArray) -> FloatArray:
        is_target = np.isin(slate, self._targets)
        p = np.where(is_target, self.target_click_prob, genuine_probs)
        return (uniforms < p).astype(np.float64)
