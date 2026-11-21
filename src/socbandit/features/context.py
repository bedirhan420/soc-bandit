"""Bağlam üretici: x_{u,a} = vec(z_u ⊗ v_a) ⊕ [1]  (boyut d·d_arm + 1)."""
from __future__ import annotations

import numpy as np

from socbandit.core.interfaces import ContextBuilder, UserRepresentation
from socbandit.core.types import FloatArray, Observation


class InteractionContextBuilder(ContextBuilder):
    def __init__(self, representation: UserRepresentation, add_bias: bool = True) -> None:
        self.representation, self.add_bias = representation, add_bias

    def dim(self, n_topics: int, d_arm: int) -> int:
        return self.representation.dim(n_topics) * d_arm + int(self.add_bias)

    def build(self, obs: Observation) -> FloatArray:
        z = self.representation.represent(obs.user_id, obs.state)
        features = np.einsum("i,aj->aij", z, obs.arm_vectors).reshape(obs.arm_vectors.shape[0], -1)
        if self.add_bias:
            features = np.hstack([features, np.ones((features.shape[0], 1))])
        return np.asarray(features, dtype=np.float64)
