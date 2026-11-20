"""
Teorik BER ifadeleri (SNR = Es/N0, Gray kodlama varsayımı).

    BPSK   : Q(sqrt(2 g))
    QPSK   : Q(sqrt(g))                         (bit başına Eb = Es/2)
    M-PSK  : (2/k) Q(sqrt(2 g) sin(pi/M))        (M > 4, yaklaşık)
    M-QAM  : (4/k)(1 - 1/sqrt(M)) Q(sqrt(3 g/(M-1)))   (yaklaşık, kare QAM)
    BFSK   : 0.5 exp(-g/2)                       (eş-evresiz)

Sönümlemeli kanallar için AWGN BER'i anlık SNR dağılımı üzerinden sayısal
olarak ortalanır (Rayleigh / Rician).
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import erfc, i0e

from .modulation import get_modem


def qfunc(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def db2lin(x):
    return 10.0 ** (np.asarray(x, dtype=float) / 10.0)


def ber_awgn_lin(name: str, g):
    """Doğrusal Es/N0 değeri (g) için teorik AWGN BER."""
    g = np.asarray(g, dtype=float)
    key = name.upper().replace("-", "")
    if key == "BFSK":
        return 0.5 * np.exp(-g / 2.0)
    m = get_modem(key)
    M, k = m.M, m.k
    if key == "BPSK":
        return qfunc(np.sqrt(2 * g))
    if key == "QPSK":
        return qfunc(np.sqrt(g))
    if m.kind == "psk":
        return np.minimum(0.5, (2.0 / k) * qfunc(np.sqrt(2 * g) * np.sin(np.pi / M)))
    return np.minimum(0.5, (4.0 / k) * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * g / (M - 1))))


def ber_awgn(name: str, snr_db):
    return ber_awgn_lin(name, db2lin(snr_db))


def hamming74_coded_ber(p):
    """
    Kodlanmamış kanal bit hata olasılığı p için Hamming(7,4) sert karar kod çözücü
    sonrası yaklaşık bilgi biti hata oranı (serpiştirme ile bağımsız hata varsayımı).
    """
    p = np.asarray(p, dtype=float)
    n, t = 7, 1
    out = np.zeros_like(p)
    for i in range(t + 1, n + 1):
        out += i * comb(n, i) * p ** i * (1 - p) ** (n - i)
    return out / n


def mcs_ber_awgn(name: str, coded: bool, snr_db):
    p = ber_awgn(name, snr_db)
    return hamming74_coded_ber(p) if coded else p


def _avg_over_pdf(f, pdf, gbar):
    val, _ = integrate.quad(lambda g: f(g) * pdf(g), 0, np.inf, limit=200,
                            points=None, epsabs=1e-12, epsrel=1e-6)
    return val


def ber_rayleigh(name: str, snr_db):
    """Rayleigh düz sönümlemede (mükemmel CSI ile eş-evreli alım) ortalama BER."""
    out = []
    for gbar in np.atleast_1d(db2lin(snr_db)):
        if name.upper() == "BPSK":
            out.append(0.5 * (1 - np.sqrt(gbar / (1 + gbar))))
        elif name.upper() == "BFSK":
            out.append(1.0 / (2.0 + gbar))
        else:
            pdf = lambda g, gb=gbar: np.exp(-g / gb) / gb
            out.append(_avg_over_pdf(lambda g: ber_awgn_lin(name, g), pdf, gbar))
    return np.array(out)


def ber_rician(name: str, snr_db, K_db: float):
    """Rician düz sönümlemede ortalama BER (K faktörü dB)."""
    K = db2lin(K_db)
    out = []
    for gbar in np.atleast_1d(db2lin(snr_db)):
        def pdf(g, gb=gbar):
            x = 2 * np.sqrt(K * (1 + K) * g / gb)
            return (1 + K) / gb * np.exp(-K - (1 + K) * g / gb + x) * i0e(x)
        out.append(_avg_over_pdf(lambda g: ber_awgn_lin(name, g), pdf, gbar))
    return np.array(out)


def required_snr_db(name: str, coded: bool, target_ber: float = 1e-3) -> float:
    """AWGN kanalında hedef BER'e ulaşmak için gereken minimum Es/N0 [dB]."""
    f = lambda s: np.log10(mcs_ber_awgn(name, coded, s) + 1e-300) - np.log10(target_ber)
    return float(brentq(f, -20, 60))


def shannon_capacity(snr_db):
    """AWGN Shannon kapasitesi [b/s/Hz] (Nyquist bant genişliğinde)."""
    return np.log2(1 + db2lin(snr_db))
