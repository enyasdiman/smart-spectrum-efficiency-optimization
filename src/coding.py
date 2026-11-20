"""
Kanal kodlama (FEC) modülü: Hamming(7,4) + serpiştirici (interleaver).

Dinamik Modülasyon ve Kodlama (AMC / DMC) için iki kod oranı kullanılır:
    R = 1     (kodsuz)
    R = 4/7   (Hamming(7,4), tek hata düzeltir)
"""
from __future__ import annotations

import numpy as np

# Sistematik üreteç matrisi G = [I4 | P]
_P = np.array([[1, 1, 0],
               [1, 0, 1],
               [0, 1, 1],
               [1, 1, 1]], dtype=np.int8)
G = np.hstack([np.eye(4, dtype=np.int8), _P])
H = np.hstack([_P.T, np.eye(3, dtype=np.int8)])

# Sendrom -> hatalı bit konumu tablosu (0 sendromu = hata yok)
_SYNDROME_TO_POS = np.full(8, -1, dtype=np.int64)
for _j in range(7):
    _s = int(H[0, _j]) * 4 + int(H[1, _j]) * 2 + int(H[2, _j])
    _SYNDROME_TO_POS[_s] = _j

CODE_RATE = 4.0 / 7.0


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.int8).reshape(-1, 4)
    return ((b.astype(np.int64) @ G) % 2).astype(np.int8).reshape(-1)


def hamming74_decode(code_bits: np.ndarray) -> np.ndarray:
    r = np.asarray(code_bits, dtype=np.int8).reshape(-1, 7).copy()
    s = (r.astype(np.int64) @ H.T) % 2
    syn = s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]
    pos = _SYNDROME_TO_POS[syn]
    rows = np.nonzero(pos >= 0)[0]
    r[rows, pos[rows]] ^= 1
    return r[:, :4].reshape(-1)


_PERM_CACHE: dict = {}


def _perm(n: int) -> np.ndarray:
    if n not in _PERM_CACHE:
        _PERM_CACHE[n] = np.random.default_rng(12345).permutation(n)
    return _PERM_CACHE[n]


def interleave(bits: np.ndarray) -> np.ndarray:
    """Sabit tohumlu sözde-rastgele serpiştirici (sönümlemede patlama hatalarını dağıtır)."""
    bits = np.asarray(bits)
    return bits[_perm(bits.size)]


def deinterleave(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits)
    out = np.empty_like(bits)
    out[_perm(bits.size)] = bits
    return out
