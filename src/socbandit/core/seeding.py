"""Tekrarlanabilirlik: tek ana tohumdan bağımsız, adlandırılmış rastgele akışlar.

Ortak Rastgele Sayılar (CRN): aynı tohum altında tüm ajanlar AYNI dünyayı (ağ, ilgiler,
katalog, kullanıcı geliş sırası, tıklama gürültü bandı) görür; yalnızca ajanın kendi
akışı (`agent:<ad>`) farklıdır. Bu, eşleştirilmiş istatistik testlerinin ön koşuludur.
"""
from __future__ import annotations

import zlib

import numpy as np


class SeedManager:
    def __init__(self, master_seed: int) -> None:
        self.master_seed = int(master_seed)

    def generator(self, stream: str) -> np.random.Generator:
        """`stream` adına göre deterministik, birbirinden bağımsız Generator."""
        key = zlib.crc32(stream.encode("utf-8"))
        return np.random.default_rng(np.random.SeedSequence([self.master_seed, key]))
