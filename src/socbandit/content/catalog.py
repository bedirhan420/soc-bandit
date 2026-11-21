"""İçerik kataloğu: her içerik bir konu vektörüdür (herkese açık)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from socbandit.core.types import FloatArray, IntArray


@dataclass(frozen=True)
class ContentCatalog:
    vectors: FloatArray                        # (m, d) satır-normalize konu vektörleri
    dominant_topic: IntArray                   # (m,)

    @property
    def n_items(self) -> int:
        return int(self.vectors.shape[0])


def generate_catalog(n_items: int, n_topics: int, concentration: float,
                     rng: np.random.Generator) -> ContentCatalog:
    """Dirichlet(concentration) ile keskin konu yapılı içerikler üretir."""
    vec = rng.dirichlet(np.full(n_topics, concentration), size=n_items)
    return ContentCatalog(vectors=vec, dominant_topic=vec.argmax(axis=1).astype(np.int64))
