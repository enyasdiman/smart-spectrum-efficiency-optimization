"""
Kanal modelleri.

SNR tanımı her yerde Es/N0'dır (sembol enerjisi / tek taraflı gürültü yoğunluğu).
Tüm sinyaller karmaşık temel bant (complex baseband) olarak işlenir; gerçel BPSK
sinyali de karmaşık AWGN'den geçer ve alıcı yalnızca gerçel kısmı kullanır.
Bu sayede simülasyon, teorik Q(sqrt(2 Es/N0)) eğrisiyle birebir örtüşür.

İçerik:
    awgn                      : Toplamsal beyaz Gauss gürültüsü
    jakes_fading              : Zamanla değişen (Doppler'li) Rayleigh / Rician sönümleme
    block_rayleigh            : Blok (yarı-statik) Rayleigh sönümleme
    exp_pdp_taps              : Üstel güç-gecikme profilli çok yollu kanal katsayıları
    apply_multipath           : Statik çok yollu (ISI) kanal
    apply_time_varying_multipath : Her yolu Doppler'li sönümlenen çok yollu kanal
    cochannel_interference    : Eş-kanal paraziti (QPSK girişimci)
    narrowband_tone           : Dar bantlı (ton) parazit
"""
from __future__ import annotations

import numpy as np


def noise_variance(snr_db, Es: float = 1.0):
    """Es/N0 [dB] -> N0 (karmaşık gürültü toplam varyansı)."""
    return Es / (10.0 ** (np.asarray(snr_db, dtype=float) / 10.0))


def complex_noise(shape, N0: float, rng: np.random.Generator) -> np.ndarray:
    return np.sqrt(N0 / 2.0) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator, Es: float = 1.0) -> np.ndarray:
    """
    Sinyale karmaşık AWGN ekler. Gürültü gücü sinyalden ölçülmez; normalize sembol
    enerjisi Es üzerinden hesaplanır (pilot/boşluk içeren çerçevelerde de doğru SNR).
    """
    N0 = float(noise_variance(snr_db, Es))
    return x + complex_noise(np.shape(x), N0, rng)


def jakes_fading(n: int, fd_norm: float, rng: np.random.Generator, K_db: float | None = None,
                 n_sinusoids: int = 64) -> np.ndarray:
    """
    Clarke/Jakes sinüsler-toplamı modeli ile zaman-korelasyonlu sönümleme katsayıları.

    Args:
        n: örnek (sembol) sayısı
        fd_norm: normalize maksimum Doppler frekansı f_D * T_s
        K_db: Rician K faktörü [dB]. None -> saf Rayleigh. np.inf -> sönümleme yok (AWGN)
        n_sinusoids: sinüs sayısı
    Returns:
        E|h|^2 = 1 olacak şekilde karmaşık katsayılar (n,)
    """
    if K_db is not None and np.isinf(K_db):
        return np.ones(n, dtype=complex)
    t = np.arange(n)
    alpha = rng.uniform(-np.pi, np.pi, n_sinusoids)
    phi = rng.uniform(-np.pi, np.pi, n_sinusoids)
    w = 2 * np.pi * fd_norm * np.cos(alpha)
    h = np.zeros(n, dtype=complex)
    chunk = 4096
    for s in range(0, n, chunk):
        tt = t[s:s + chunk, None]
        h[s:s + chunk] = np.exp(1j * (tt * w[None, :] + phi[None, :])).sum(axis=1)
    h /= np.sqrt(n_sinusoids)
    if K_db is None:
        return h
    K = 10.0 ** (K_db / 10.0)
    th0 = rng.uniform(-np.pi, np.pi)
    ph0 = rng.uniform(-np.pi, np.pi)
    los = np.exp(1j * (2 * np.pi * fd_norm * np.cos(th0) * t + ph0))
    return np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * h


def block_rayleigh(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Her block_len sembolde bir değişen yarı-statik Rayleigh katsayıları."""
    nb = int(np.ceil(n / block_len))
    hb = (rng.standard_normal(nb) + 1j * rng.standard_normal(nb)) / np.sqrt(2)
    return np.repeat(hb, block_len)[:n]


def iid_rayleigh(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sembolden sembole bağımsız Rayleigh (orijinal notebook'taki model)."""
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def exp_pdp_taps(L: int, decay_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Üstel güç-gecikme profili (PDP) ile L yollu kanal.
    rng None ise yol genlikleri deterministik (gerçel), değilse Rayleigh dağılımlıdır.
    Toplam güç 1'e normalize edilir.
    """
    p = 10.0 ** (-decay_db * np.arange(L) / 10.0)
    p /= p.sum()
    if rng is None:
        return np.sqrt(p).astype(complex)
    g = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2)
    return np.sqrt(p) * g


def apply_multipath(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Statik çok yollu kanal: y[n] = sum_l h[l] x[n-l]."""
    return np.convolve(x, taps)[: len(x)]


def apply_time_varying_multipath(x: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Zamanla değişen çok yollu kanal. H: (N, L) -> y[n] = sum_l H[n,l] x[n-l].
    """
    N, L = H.shape
    y = np.zeros(N, dtype=complex)
    for l in range(L):
        y[l:] += H[l:, l] * x[: N - l]
    return y


def time_varying_multipath_gains(n: int, pdp: np.ndarray, fd_norm: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """Her yolu bağımsız Jakes sönümlemeli (N, L) kanal kazanç matrisi."""
    p = np.abs(pdp) ** 2
    p = p / p.sum()
    return np.stack([np.sqrt(pl) * jakes_fading(n, fd_norm, rng) for pl in p], axis=1)


def cochannel_interference(n: int, sir_db: float, rng: np.random.Generator,
                           Es: float = 1.0) -> np.ndarray:
    """Rastgele QPSK eş-kanal girişimci (sabit rastgele faz döndürmeli)."""
    P = Es / 10.0 ** (sir_db / 10.0)
    sym = ((2 * rng.integers(0, 2, n) - 1) + 1j * (2 * rng.integers(0, 2, n) - 1)) / np.sqrt(2)
    return np.sqrt(P) * sym * np.exp(1j * rng.uniform(-np.pi, np.pi))


def narrowband_tone(n: int, f_norm: float, power: float, rng: np.random.Generator) -> np.ndarray:
    """Dar bantlı ton paraziti; f_norm örnekleme frekansına göre normalize frekans."""
    return np.sqrt(power) * np.exp(1j * (2 * np.pi * f_norm * np.arange(n) + rng.uniform(-np.pi, np.pi)))
