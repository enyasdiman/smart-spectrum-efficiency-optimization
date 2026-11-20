"""
Modülasyon / demodülasyon modülü.

Tüm doğrusal (lineer) kümelenmeler (constellation) Gray kodlu ve ortalama sembol
enerjisi Es = 1 olacak şekilde normalize edilmiştir. Böylece kanal modülünde
SNR = Es/N0 tanımı tüm şemalar için tutarlıdır (orijinal notebook'taki 3 dB'lik
BPSK sapmasının kaynağı bu tutarsızlıktı).

Desteklenen şemalar:
    BFSK (eş-evresiz / non-coherent, ikili ortogonal FSK)
    BPSK, QPSK, 8PSK
    16QAM, 64QAM, 256QAM
"""
from __future__ import annotations

import numpy as np


def gray(n):
    """İkili sayıyı Gray koduna çevirir (skaler veya dizi)."""
    return n ^ (n >> 1)


class LinearModem:
    """PSK / kare QAM için Gray kodlu modem."""

    coherent = True
    dims = 1          # her sembol tek karmaşık boyut kullanır
    bw_factor = 1.0   # Nyquist bant genişliği çarpanı (sembol başına kanal kullanımı)

    def __init__(self, name: str, kind: str, M: int):
        if kind not in ("psk", "qam"):
            raise ValueError("kind 'psk' veya 'qam' olmalı")
        self.name, self.kind, self.M = name, kind, int(M)
        self.k = int(round(np.log2(M)))
        if 2 ** self.k != self.M:
            raise ValueError("M, 2'nin kuvveti olmalı")
        self.offset = np.pi / 4 if (kind == "psk" and M == 4) else 0.0
        self.constellation = self._build()
        labels = np.arange(self.M)
        self.bit_table = ((labels[:, None] >> np.arange(self.k - 1, -1, -1)) & 1).astype(np.int8)
        self._weights = 1 << np.arange(self.k - 1, -1, -1)

    # ------------------------------------------------------------------ #
    def _build(self) -> np.ndarray:
        M = self.M
        c = np.zeros(M, dtype=complex)
        if self.kind == "psk":
            for i in range(M):
                c[gray(i)] = np.exp(1j * (2 * np.pi * i / M + self.offset))
        else:
            m = int(round(np.sqrt(M)))
            if m * m != M:
                raise ValueError("Yalnızca kare QAM desteklenir")
            h = self.k // 2
            levels = 2 * np.arange(m) - (m - 1)
            for i in range(m):
                for q in range(m):
                    c[(gray(i) << h) | gray(q)] = levels[i] + 1j * levels[q]
            c /= np.sqrt(2 * (M - 1) / 3.0)     # Es = 1
        return c

    # ------------------------------------------------------------------ #
    def bits_to_labels(self, bits: np.ndarray) -> np.ndarray:
        b = np.asarray(bits).reshape(-1, self.k)
        return b @ self._weights

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        return self.constellation[self.bits_to_labels(bits)]

    def slice_labels(self, r: np.ndarray) -> np.ndarray:
        """En yakın kümelenme noktasının etiketini (hızlı, eksen bazlı) bulur."""
        r = np.asarray(r)
        if self.kind == "psk":
            if self.M == 2:
                idx = (np.real(r) < 0).astype(np.int64)
            else:
                ang = np.angle(r) - self.offset
                idx = np.round(ang / (2 * np.pi / self.M)).astype(np.int64) % self.M
            return gray(idx)
        m = int(round(np.sqrt(self.M)))
        h = self.k // 2
        scale = np.sqrt(2 * (self.M - 1) / 3.0)
        xi = np.clip(np.round((np.real(r) * scale + (m - 1)) / 2), 0, m - 1).astype(np.int64)
        xq = np.clip(np.round((np.imag(r) * scale + (m - 1)) / 2), 0, m - 1).astype(np.int64)
        return (gray(xi) << h) | gray(xq)

    def hard_decision(self, r: np.ndarray) -> np.ndarray:
        """Alınan sembolleri en yakın kümelenme noktasına yuvarlar."""
        return self.constellation[self.slice_labels(r)]

    def demodulate(self, r: np.ndarray) -> np.ndarray:
        return self.bit_table[self.slice_labels(r)].reshape(-1)

    def __repr__(self):
        return f"LinearModem({self.name})"


class NoncoherentBFSK:
    """
    Eş-evresiz (non-coherent) ikili ortogonal FSK.

    Her sembol iki ortogonal tondan birinde enerji taşır. Sembol vektörü (N, 2)
    boyutundadır. Alıcı kanal fazını bilmeden |y0|^2 ile |y1|^2'yi karşılaştırır,
    bu yüzden kanal kestirimi (pilot) gerektirmez -> hızlı sönümlemede dayanıklıdır.
    Bant genişliği iki kat (bw_factor = 2) olduğundan spektral verimlilik 0.5 b/s/Hz.
    """

    name = "BFSK"
    kind = "fsk"
    M = 2
    k = 1
    dims = 2
    coherent = False
    bw_factor = 2.0

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits).astype(np.int64).reshape(-1)
        s = np.zeros((bits.size, 2), dtype=complex)
        s[np.arange(bits.size), bits] = 1.0
        return s

    def demodulate(self, r: np.ndarray) -> np.ndarray:
        return (np.abs(r[:, 1]) ** 2 > np.abs(r[:, 0]) ** 2).astype(np.int8)

    def __repr__(self):
        return "NoncoherentBFSK()"


_MODEM_SPECS = {
    "BPSK": ("psk", 2),
    "QPSK": ("psk", 4),
    "8PSK": ("psk", 8),
    "16QAM": ("qam", 16),
    "64QAM": ("qam", 64),
    "256QAM": ("qam", 256),
}
_CACHE: dict = {}


def get_modem(name: str):
    """İsme göre (önbellekli) modem nesnesi döndürür."""
    key = name.upper().replace("-", "")
    if key not in _CACHE:
        if key == "BFSK":
            _CACHE[key] = NoncoherentBFSK()
        elif key in _MODEM_SPECS:
            kind, M = _MODEM_SPECS[key]
            _CACHE[key] = LinearModem(key, kind, M)
        else:
            raise KeyError(f"Bilinmeyen modülasyon: {name}")
    return _CACHE[key]


ALL_MODULATIONS = ["BFSK", "BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "256QAM"]
