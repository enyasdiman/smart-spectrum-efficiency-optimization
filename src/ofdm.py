"""
OFDM (Dikgen Frekans Bölmeli Çoğullama) ve adaptif bit yükleme.

Frekans seçici çok yollu kanal, döngüsel önek (CP) sayesinde her alt taşıyıcıda düz
sönümlemeye dönüşür ve tek-musluklu (one-tap) ekolayzırla düzeltilir.
"""
from __future__ import annotations

import numpy as np

from .modulation import get_modem
from .theory import required_snr_db, db2lin


def ofdm_modulate(X: np.ndarray, cp: int) -> np.ndarray:
    """X: (n_sym, N) frekans alanı semboller -> zaman alanı seri sinyal (birim güç korunur)."""
    N = X.shape[1]
    x = np.fft.ifft(X, axis=1) * np.sqrt(N)
    x = np.concatenate([x[:, -cp:], x], axis=1) if cp > 0 else x
    return x.reshape(-1)


def ofdm_demodulate(y: np.ndarray, N: int, cp: int) -> np.ndarray:
    Y = y.reshape(-1, N + cp)[:, cp:]
    return np.fft.fft(Y, axis=1) / np.sqrt(N)


def ls_channel_estimate(Y_pilot: np.ndarray, X_pilot: np.ndarray) -> np.ndarray:
    """Önsöz (preamble) OFDM sembolü ile en küçük kareler (LS) kanal kestirimi."""
    return Y_pilot / X_pilot


def dft_denoise_estimate(H_ls: np.ndarray, n_taps: int) -> np.ndarray:
    """
    DFT tabanlı kanal kestirimi iyileştirmesi: LS kestirimini zaman alanına taşıyıp
    kanal uzunluğu (<= CP) dışındaki gürültü katsayılarını sıfırlar (~10log10(N/L) dB kazanç).
    """
    N = len(H_ls)
    h = np.fft.ifft(H_ls)
    h[n_taps:] = 0
    return np.fft.fft(h)


def bit_loading_table(target_ber: float = 1e-3, schemes=("BPSK", "QPSK", "16QAM", "64QAM", "256QAM")):
    """Her modülasyon için gereken SNR eşikleri [(eşik_dB, isim, bit)] (artan sırada)."""
    tab = [(required_snr_db(s, False, target_ber), s, get_modem(s).k) for s in schemes]
    return sorted(tab)


def adaptive_bit_loading(snr_sc_db: np.ndarray, table) -> list:
    """
    Alt taşıyıcı SNR'larına göre her alt taşıyıcıya modülasyon atar.
    Eşiği hiçbir şemayı sağlamayan alt taşıyıcılar kapatılır (None, 0 bit).
    """
    out = []
    for s in snr_sc_db:
        choice = None
        for thr, name, k in table:
            if s >= thr:
                choice = name
        out.append(choice)
    return out
