"""Gözlem ağırlıklandırma stratejileri (savunma). Uniform = Null Object."""
from __future__ import annotations

from socbandit.core.interfaces import SampleWeighter
from socbandit.core.registries import WEIGHTERS
from socbandit.core.types import FloatArray


@WEIGHTERS.register("uniform")
class UniformWeighter(SampleWeighter):
    def weight(self, context: FloatArray, radius: float) -> float:
        return 1.0


@WEIGHTERS.register("trust_radius")
class TrustRadiusWeighter(SampleWeighter):
    """w = min(1, c / radius),  radius = sqrt(xᵀ M⁻¹_{t-1} x).

    Cheng et al. (2025, IEEE TNSE) Alg. 1 satır 8: ω_{e,t} = min{1, λ / ‖x_e‖_{M_{t-1}⁻¹}}.
    Ağırlık formu makaleyle AYNIDIR. Dikkat:
    - `c` makaledeki eşik katsayısı λ'dır; ridge düzenlileştirme `ridge_lambda` ile KARIŞTIRMAYIN.
    - Makale λ = √d / (C·E_c) seçer (C: bilinmeyen bozulma bütçesi) -> burada `c` hiperparametre.
    - Radius, tur BAŞINDAKİ M_{t-1} ile hesaplanır (tur içi güncellemeden önce).
    - Makalenin ikinci bileşeni (β içindeki σ⁻²λE_cC terimi) uygulanmaz: yalnız ağırlıklı ridge.
    - Makale σ'lı M = I + σ⁻²Σω·xxᵀ kullanır; burada σ=1 varsayımıyla `c` göreli ölçeklenir.
    """

    def __init__(self, c: float = 1.0, eps: float = 1e-8) -> None:
        self.c, self.eps = c, eps

    def weight(self, context: FloatArray, radius: float) -> float:
        return min(1.0, self.c / max(radius, self.eps))
