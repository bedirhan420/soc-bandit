"""Bağlam üretici: x_{u,a} = vec(z_u ⊗ v_a) ⊕ [1]  (boyut d·d_arm + 1)."""
from __future__ import annotations

from socbandit.core.interfaces import ContextBuilder, UserRepresentation
from socbandit.core.types import FloatArray, Observation


class InteractionContextBuilder(ContextBuilder):
    def __init__(self, representation: UserRepresentation, add_bias: bool = True) -> None:
        self.representation, self.add_bias = representation, add_bias

    def dim(self, n_topics: int, d_arm: int) -> int:
        return self.representation.dim(n_topics) * d_arm + int(self.add_bias)

    def build(self, obs: Observation) -> FloatArray:
        # TODO(Hafta 3): z = representation.represent(obs.user_id, obs.state);
        #   X = np.einsum('i,aj->aij', z, obs.arm_vectors).reshape(n_arms, -1); bias sütunu ekle
        raise NotImplementedError
