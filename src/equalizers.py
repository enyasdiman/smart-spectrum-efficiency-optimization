"""
Adaptif ekolayzırlar.

Konvansiyon: regresör x[n] = [r[n], r[n-1], ..., r[n-L+1]]^T, çıkış y[n] = w^H x[n],
hata e[n] = d[n] - y[n], LMS güncellemesi w <- w + mu * x[n] * conj(e[n]).

Orijinal notebook'taki LMS'in ıraksamasının (NaN -> BER = 0.5) nedenleri:
    1) y = w^H x kullanılırken güncellemenin w + mu*e*conj(x) yazılması (yanlış gradyan yönü
       -> karmaşık sinyallerde kararsızlık),
    2) Karar gecikmesinin (decision delay) hesaba katılmaması (referans hizasızlığı),
    3) Sembolden sembole bağımsız (i.i.d.) Rayleigh kanalın doğrusal bir FIR ekolayzırla
       izlenememesi (kanal her sembolde tamamen değişiyor; pilot tabanlı kestirim gerekir).

Sağlanan algoritmalar:
    lms_equalize   : LMS / NLMS (eğitim + karar-yönlendirmeli mod)
    rls_equalize   : RLS (üstel unutma faktörlü)
    dfe_equalize   : Karar geri beslemeli ekolayzır (NLMS ile uyarlanır)
    mmse_equalizer : Kanal ve N0 biliniyorsa kapalı-form Wiener (MMSE) çözümü (referans)
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def regressor_matrix(r: np.ndarray, L: int) -> np.ndarray:
    rp = np.concatenate([np.zeros(L - 1, dtype=complex), np.asarray(r, dtype=complex)])
    return sliding_window_view(rp, L)[:, ::-1]


def _make_slicer(constellation: np.ndarray):
    c = np.asarray(constellation)

    def slicer(y):
        return c[np.argmin(np.abs(c - y))]
    return slicer


def lms_equalize(r, train_symbols, constellation, L=11, mu=0.01, delay=None,
                 n_train=None, normalized=False, eps=1e-6):
    """
    LMS/NLMS doğrusal ekolayzır.

    Args:
        r: alınan semboller (N,)
        train_symbols: gönderilen semboller (en az n_train tanesi eğitim için kullanılır)
        constellation: karar-yönlendirmeli (DD) mod için kümelenme noktaları
        L: musluk sayısı, mu: adım boyu, delay: karar gecikmesi (varsayılan L//2)
        n_train: eğitim sembolü sayısı (sonrası DD)
    Returns:
        s_hat: s[0..N-delay-1] kestirimleri (ekolayzır çıkışı, karar öncesi)
        mse: her adımdaki |e|^2
        w: son ağırlıklar
    """
    r = np.asarray(r, dtype=complex)
    N = len(r)
    delay = L // 2 if delay is None else delay
    n_train = len(train_symbols) if n_train is None else n_train
    X = regressor_matrix(r, L)
    w = np.zeros(L, dtype=complex)
    y = np.zeros(N, dtype=complex)
    mse = np.zeros(N)
    slicer = _make_slicer(constellation)
    for n in range(N):
        x = X[n]
        yn = np.vdot(w, x)
        y[n] = yn
        k = n - delay
        if k < 0:
            continue
        d = train_symbols[k] if k < n_train else slicer(yn)
        e = d - yn
        step = mu / (eps + np.real(np.vdot(x, x))) if normalized else mu
        w += step * x * np.conj(e)
        mse[n] = np.abs(e) ** 2
    return y[delay:], mse[delay:], w


def rls_equalize(r, train_symbols, constellation, L=11, lam=0.99, delta=0.01,
                 delay=None, n_train=None):
    """Üstel ağırlıklı RLS ekolayzır (hızlı yakınsama, zamanla değişen kanalı iyi izler)."""
    r = np.asarray(r, dtype=complex)
    N = len(r)
    delay = L // 2 if delay is None else delay
    n_train = len(train_symbols) if n_train is None else n_train
    X = regressor_matrix(r, L)
    w = np.zeros(L, dtype=complex)
    P = np.eye(L, dtype=complex) / delta
    y = np.zeros(N, dtype=complex)
    mse = np.zeros(N)
    slicer = _make_slicer(constellation)
    inv_lam = 1.0 / lam
    for n in range(N):
        x = X[n]
        yn = np.vdot(w, x)
        y[n] = yn
        k = n - delay
        if k < 0:
            continue
        d = train_symbols[k] if k < n_train else slicer(yn)
        e = d - yn
        Px = P @ x
        g = Px / (lam + np.real(np.vdot(x, Px)))
        w += g * np.conj(e)
        P = (P - np.outer(g, np.conj(x) @ P)) * inv_lam
        mse[n] = np.abs(e) ** 2
    return y[delay:], mse[delay:], w


def dfe_equalize(r, train_symbols, constellation, L_ff=11, L_fb=4, mu=0.05,
                 delay=None, n_train=None, eps=1e-6):
    """
    Karar geri beslemeli ekolayzır (DFE). İleri besleme filtresi alınan sinyali,
    geri besleme filtresi geçmiş kararları kullanarak ardıl ISI'yı (post-cursor) iptal eder.
    NLMS ile uyarlanır.
    """
    r = np.asarray(r, dtype=complex)
    N = len(r)
    delay = L_ff // 2 if delay is None else delay
    n_train = len(train_symbols) if n_train is None else n_train
    X = regressor_matrix(r, L_ff)
    w = np.zeros(L_ff + L_fb, dtype=complex)
    past = np.zeros(L_fb, dtype=complex)     # [d[k-1], d[k-2], ...]
    y = np.zeros(N, dtype=complex)
    mse = np.zeros(N)
    slicer = _make_slicer(constellation)
    for n in range(N):
        k = n - delay
        z = np.concatenate([X[n], past])
        yn = np.vdot(w, z)
        y[n] = yn
        if k < 0:
            continue
        d = train_symbols[k] if k < n_train else slicer(yn)
        e = d - yn
        w += mu / (eps + np.real(np.vdot(z, z))) * z * np.conj(e)
        mse[n] = np.abs(e) ** 2
        if L_fb:
            past = np.roll(past, 1)
            past[0] = d
    return y[delay:], mse[delay:], w


def mmse_equalizer(h: np.ndarray, N0: float, L: int = 11, delay: int | None = None):
    """
    Bilinen kanal h ve gürültü N0 için kapalı-form doğrusal MMSE (Wiener) ekolayzır.
    delay None ise MSE'yi en aza indiren gecikme seçilir.
    Returns: (w, delay, mse)
    """
    h = np.asarray(h, dtype=complex)
    Lh = len(h)
    Ltot = L + Lh - 1
    Hm = np.zeros((L, Ltot), dtype=complex)
    for i in range(L):
        Hm[i, i:i + Lh] = h
    R = Hm @ Hm.conj().T + N0 * np.eye(L)
    Rinv = np.linalg.inv(R)
    best = None
    delays = range(Ltot) if delay is None else [delay]
    for D in delays:
        p = Hm[:, D]
        w = Rinv @ p
        mse = float(np.real(1 - np.vdot(p, w)))
        if best is None or mse < best[2]:
            best = (w, D, mse)
    return best


def apply_fir_equalizer(r: np.ndarray, w: np.ndarray, delay: int) -> np.ndarray:
    X = regressor_matrix(r, len(w))
    y = X @ np.conj(w)
    return y[delay:]


# Hesaplama karmaşıklığı (sembol başına yaklaşık karmaşık çarpma sayısı)
def complexity_per_symbol(alg: str, L: int, L_fb: int = 0) -> int:
    alg = alg.upper()
    if alg in ("LMS", "NLMS"):
        return 2 * L + (L if alg == "NLMS" else 0)
    if alg == "RLS":
        return 4 * L * L + 4 * L
    if alg == "DFE":
        return 3 * (L + L_fb)
    if alg == "MMSE":
        return L
    raise ValueError(alg)
