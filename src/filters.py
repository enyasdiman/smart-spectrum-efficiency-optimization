"""
Darbe şekillendirme ve klasik filtreleme.

    rrc_taps / rc_taps         : Kök yükseltilmiş kosinüs / yükseltilmiş kosinüs
    pulse_shape / matched_filter_sample : Verici şekillendirme + alıcı uyumlu filtre
    design_fir                 : AGF / YGF / BGF (LPF/HPF/BPF) FIR tasarımı (firwin)
    detect_tone / notch_filter : Spektral tarama ile dar bantlı parazit tespiti ve çentik filtresi
    occupied_bandwidth         : %99 güç bant genişliği
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def rrc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """Kök yükseltilmiş kosinüs (RRC) filtresi, birim enerjiye normalize."""
    N = span * sps
    t = np.arange(-N / 2, N / 2 + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1.0 - beta + 4 * beta / np.pi
        elif beta > 0 and np.isclose(abs(ti), 1 / (4 * beta)):
            h[i] = (beta / np.sqrt(2)) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                          + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def rc_taps(beta: float, sps: int, span: int) -> np.ndarray:
    """Yükseltilmiş kosinüs (RC) filtresi (Nyquist; tepe = 1)."""
    N = span * sps
    t = np.arange(-N / 2, N / 2 + 1) / sps
    h = np.sinc(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.cos(np.pi * beta * t) / (1 - (2 * beta * t) ** 2)
    sing = np.isclose(np.abs(2 * beta * t), 1.0)
    c[sing] = np.pi / 4
    return h * c


def pulse_shape(symbols: np.ndarray, taps: np.ndarray, sps: int) -> np.ndarray:
    up = np.zeros(len(symbols) * sps, dtype=complex)
    up[::sps] = symbols
    return np.convolve(up, taps)


def matched_filter_sample(rx: np.ndarray, taps: np.ndarray, sps: int, n_sym: int) -> np.ndarray:
    """Uyumlu filtre + optimum anda örnekleme (toplam gecikme = len(taps)-1)."""
    y = np.convolve(rx, np.conj(taps[::-1]))
    d = len(taps) - 1
    return y[d: d + n_sym * sps: sps]


def design_fir(kind: str, cutoff, numtaps: int = 101, fs: float = 1.0) -> np.ndarray:
    """
    kind: 'lowpass' | 'highpass' | 'bandpass' | 'bandstop'
    cutoff: kesim frekansı (bandpass için [f1, f2]), fs'e göre.
    """
    pass_zero = {"lowpass": True, "highpass": False, "bandpass": False, "bandstop": True}[kind]
    if kind == "highpass" and numtaps % 2 == 0:
        numtaps += 1
    return signal.firwin(numtaps, cutoff, pass_zero=pass_zero, fs=fs)


def detect_tone(x: np.ndarray, nfft: int = 4096, threshold_db: float = 10.0):
    """
    Welch PSD ile dar bantlı parazit (ton) arar. Medyan PSD'nin threshold_db üzerinde bir
    tepe bulunursa normalize frekansını döndürür, yoksa None.
    """
    f, p = signal.welch(x, fs=1.0, nperseg=min(nfft, len(x)), return_onesided=False)
    p_db = 10 * np.log10(p + 1e-20)
    i = int(np.argmax(p_db))
    if p_db[i] - np.median(p_db) > threshold_db:
        return float(f[i])
    return None


def notch_filter(x: np.ndarray, f0: float, Q: float = 30.0) -> np.ndarray:
    """
    Karmaşık sinyal için tek taraflı (yalnızca +f0'da) IIR çentik filtresi.
    Gerçel katsayılı iirnotch ±f_ref'te çentik açar; sinyali f_ref'e kaydırarak
    çentiği yalnızca parazitin bulunduğu f0'a hizalarız (-f0'daki faydalı sinyal korunur).
    """
    f_ref = 0.25
    n = np.arange(len(x))
    b, a = signal.iirnotch(f_ref, Q, fs=1.0)
    shift = np.exp(2j * np.pi * (f_ref - f0) * n)   # f0 -> f_ref
    y = signal.lfilter(b, a, x * shift)
    return y * np.conj(shift)


def occupied_bandwidth(x: np.ndarray, fs: float = 1.0, frac: float = 0.99, nperseg: int = 2048) -> float:
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, return_onesided=False)
    idx = np.argsort(f)
    f, p = f[idx], p[idx]
    c = np.cumsum(p) / np.sum(p)
    lo = f[np.searchsorted(c, (1 - frac) / 2)]
    hi = f[np.searchsorted(c, 1 - (1 - frac) / 2)]
    return float(hi - lo)


def psd(x: np.ndarray, fs: float = 1.0, nperseg: int = 2048):
    f, p = signal.welch(x, fs=fs, nperseg=nperseg, return_onesided=False)
    idx = np.argsort(f)
    return f[idx], p[idx]
