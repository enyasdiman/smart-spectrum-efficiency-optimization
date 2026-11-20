"""
Proje deneyleri. Her fonksiyon bir figür üretir (results/ altına kaydeder) ve
sayısal sonuçları sözlük olarak döndürür. run_all.py ve notebook bu fonksiyonları çağırır.
"""
from __future__ import annotations

import json
import os
import pickle
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from . import amc
from . import channels as ch
from . import equalizers as eq
from . import filters as flt
from . import ofdm
from . import theory as th
from .modulation import get_modem, ALL_MODULATIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.35,
                     "font.size": 10, "axes.titleweight": "bold"})


def _save(fig, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    return path


# ===========================================================================
# 1) AWGN BER + spektral verimlilik
# ===========================================================================
def exp_ber_awgn(n_bits=240_000, seed=1):
    rng = np.random.default_rng(seed)
    snrs = np.arange(-2, 33, 2)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    res = {}
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c, name in zip(colors, ALL_MODULATIONS):
        m = get_modem(name)
        sim = []
        for s in snrs:
            bits = rng.integers(0, 2, n_bits - n_bits % (m.k * 7))
            r = ch.awgn(m.modulate(bits), s, rng)
            sim.append(np.mean(m.demodulate(r) != bits))
        sim = np.array(sim)
        theo = th.ber_awgn(name, snrs)
        res[name] = dict(snr_db=snrs.tolist(), sim=sim.tolist(), theory=theo.tolist())
        ok = sim > 0
        ax[0].semilogy(snrs[ok], sim[ok], "o", color=c, ms=5)
        ax[0].semilogy(snrs, theo, "-", color=c, label=name)
    ax[0].set_ylim(1e-5, 0.6)
    ax[0].set_xlabel("Es/N0 (dB)"); ax[0].set_ylabel("BER")
    ax[0].set_title("AWGN: simülasyon (nokta) vs teori (çizgi)")
    ax[0].legend(ncol=2)

    # Spektral verimlilik vs gereken SNR (BER = 1e-3)
    s_axis = np.linspace(-5, 32, 200)
    ax[1].plot(s_axis, th.shannon_capacity(s_axis), "k-", lw=2, label="Shannon sınırı log2(1+SNR)")
    req = {}
    for m in amc.MCS_TABLE:
        r = th.required_snr_db(m.mod, m.coded, 1e-3)
        req[m.name] = r
        mk = "s" if m.coded else "o"
        ax[1].plot(r, m.rate, mk, ms=8, color="tab:orange" if m.coded else "tab:blue")
        ax[1].annotate(m.name, (r, m.rate), textcoords="offset points", xytext=(5, -10), fontsize=8)
    ax[1].plot([], [], "o", color="tab:blue", label="Kodsuz")
    ax[1].plot([], [], "s", color="tab:orange", label="Hamming(7,4)")
    ax[1].set_xlabel("BER = 1e-3 için gereken Es/N0 (dB)")
    ax[1].set_ylabel("Spektral verimlilik (b/s/Hz)")
    ax[1].set_title("MCS tablosu: verimlilik / dayanıklılık ödünleşimi")
    ax[1].legend(loc="upper left")
    path = _save(fig, "01_ber_awgn_ve_spektral_verimlilik.png")
    # simülasyon - teori uyumu (BER > 1e-4 olan noktalarda ortalama göreli hata)
    errs = []
    for name in ALL_MODULATIONS:
        s, t = np.array(res[name]["sim"]), np.array(res[name]["theory"])
        mask = (t > 1e-4) & (t < 0.1)
        errs.append(np.mean(np.abs(s[mask] - t[mask]) / t[mask]))
    return dict(figure=path, required_snr_db=req, mean_rel_err=float(np.mean(errs)), curves=res)


# ===========================================================================
# 2) Sönümlemeli kanal: orijinal (CSI'sız) yaklaşımın düzeltilmesi
# ===========================================================================
def exp_fading(n_frames=150, seed=2):
    rng = np.random.default_rng(seed)
    cfg = amc.FrameConfig()
    snrs = np.arange(0, 37, 3)
    mods = ["BPSK", "QPSK", "16QAM"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    out = {}
    cols = {"BPSK": "tab:blue", "QPSK": "tab:green", "16QAM": "tab:red"}
    for name in mods:
        m = get_modem(name)
        b_nocsi, b_perf, b_pilot, b_iid = [], [], [], []
        for s in snrs:
            e = np.zeros(4); nb = 0
            N0 = float(ch.noise_variance(s))
            for _ in range(n_frames):
                h = ch.jakes_fading(cfg.T, 1e-3, rng)
                bits = rng.integers(0, 2, cfg.n_data * m.k)
                x = np.ones(cfg.T, dtype=complex)
                x[cfg.data_idx] = m.modulate(bits)
                y = h * x + ch.complex_noise(cfg.T, N0, rng)
                _, hd = amc.estimate_channel(y, cfg)
                yd = y[cfg.data_idx]
                e[0] += np.sum(m.demodulate(yd) != bits)                        # CSI yok
                e[1] += np.sum(m.demodulate(yd / h[cfg.data_idx]) != bits)       # mükemmel CSI
                e[2] += np.sum(m.demodulate(yd / hd) != bits)                    # pilot kestirimi
                # orijinal notebook modeli: i.i.d. Rayleigh, ekolayzırsız
                hi = ch.iid_rayleigh(cfg.n_data, rng)
                yi = hi * m.modulate(bits) + ch.complex_noise(cfg.n_data, N0, rng)
                e[3] += np.sum(m.demodulate(yi) != bits)
                nb += bits.size
            b_nocsi.append(e[0] / nb); b_perf.append(e[1] / nb); b_pilot.append(e[2] / nb); b_iid.append(e[3] / nb)
        theo = th.ber_rayleigh(name, snrs)
        c = cols[name]
        ax[0].semilogy(snrs, theo, "-", color=c, lw=2, label=f"{name} teori (Rayleigh)")
        ax[0].semilogy(snrs, np.maximum(b_perf, 1e-7), "o", color=c, mfc="none", label=f"{name} mükemmel CSI")
        ax[0].semilogy(snrs, np.maximum(b_pilot, 1e-7), "^--", color=c, ms=5, label=f"{name} pilot kestirimi")
        ax[0].semilogy(snrs, b_iid, ":", color=c, alpha=0.8, label=f"{name} orijinal (CSI yok)")
        out[name] = dict(snr_db=snrs.tolist(), theory=theo.tolist(), perfect_csi=b_perf,
                         pilot_csi=b_pilot, no_csi_jakes=b_nocsi, original_iid_no_eq=b_iid)
    ax[0].set_ylim(1e-5, 0.7)
    ax[0].set_xlabel("Ortalama Es/N0 (dB)"); ax[0].set_ylabel("BER")
    ax[0].set_title("Rayleigh sönümleme (f_D·T_s = 1e-3): orijinal BER≈0.5 sorunu çözüldü")
    ax[0].legend(fontsize=7.5, ncol=2)

    # Rician K etkisi (16QAM)
    for K, c in zip([0, 3, 6, 10, 20], plt.cm.viridis(np.linspace(0, 0.9, 5))):
        ax[1].semilogy(snrs, th.ber_rician("16QAM", snrs, K), color=c, label=f"Rician K={K} dB")
    ax[1].semilogy(snrs, th.ber_rayleigh("16QAM", snrs), "k--", label="Rayleigh (K=-∞)")
    ax[1].semilogy(snrs, th.ber_awgn("16QAM", snrs), "k:", label="AWGN (K=∞)")
    ax[1].set_ylim(1e-6, 0.5)
    ax[1].set_xlabel("Ortalama Es/N0 (dB)"); ax[1].set_ylabel("BER")
    ax[1].set_title("16QAM: görüş hattı (LOS) bileşeninin etkisi")
    ax[1].legend(fontsize=8)
    path = _save(fig, "02_sonumleme_ber.png")
    return dict(figure=path, curves=out)


# ===========================================================================
# 3) Darbe şekillendirme ve spektrum
# ===========================================================================
def exp_pulse_shaping(n_sym=20000, sps=8, seed=3):
    rng = np.random.default_rng(seed)
    m = get_modem("QPSK")
    sym = m.modulate(rng.integers(0, 2, 2 * n_sym))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    res = {}
    rect = np.ones(sps) / np.sqrt(sps)
    x = flt.pulse_shape(sym, rect, sps)
    f, p = flt.psd(x, fs=sps)
    ax[0].plot(f, 10 * np.log10(p / p.max()), label="Dikdörtgen (filtresiz)", color="gray")
    res["rect_obw_99"] = flt.occupied_bandwidth(x, fs=sps)
    for beta, c in zip([0.2, 0.35, 0.5, 1.0], ["tab:blue", "tab:green", "tab:orange", "tab:red"]):
        taps = flt.rrc_taps(beta, sps, 12)
        x = flt.pulse_shape(sym, taps, sps)
        f, p = flt.psd(x, fs=sps)
        ax[0].plot(f, 10 * np.log10(p / p.max()), color=c, label=f"RRC β={beta}")
        obw = flt.occupied_bandwidth(x, fs=sps)
        # uyumlu filtre sonrası ISI-free kontrolü (gürültüsüz)
        rx = flt.matched_filter_sample(x, taps, sps, n_sym)
        evm = np.sqrt(np.mean(np.abs(rx[20:-20] - sym[20:-20]) ** 2))
        res[f"rrc_{beta}"] = dict(obw_99=obw, eff_bps_hz=2 / obw, evm_noiseless=float(evm))
    ax[0].set_xlim(-2, 2); ax[0].set_ylim(-60, 3)
    ax[0].set_xlabel("Frekans (sembol hızına normalize, f/R_s)"); ax[0].set_ylabel("Normalize PSD (dB)")
    ax[0].set_title("QPSK spektrumu: darbe şekillendirme")
    ax[0].legend(fontsize=8)
    # RC dürtü yanıtı
    t = np.arange(-6 * sps, 6 * sps + 1) / sps
    for beta, c in zip([0.2, 0.5, 1.0], ["tab:blue", "tab:orange", "tab:red"]):
        ax[1].plot(t, flt.rc_taps(beta, sps, 12), color=c, label=f"RC β={beta}")
    ax[1].set_xticks(range(-6, 7)); ax[1].set_xlabel("t / T_s")
    ax[1].set_title("Yükseltilmiş kosinüs: T_s katlarında sıfır geçiş (ISI yok)")
    ax[1].legend(fontsize=8)
    # Göz diyagramı (β = 0.35, 12 dB)
    taps = flt.rrc_taps(0.35, sps, 12)
    x = flt.pulse_shape(sym[:3000], taps, sps)
    x = ch.awgn(x, 25, rng)
    y = np.convolve(x, taps[::-1])
    d = len(taps) - 1
    for k in range(200, 500):
        seg = y[d + k * sps - sps: d + k * sps + sps + 1]
        ax[2].plot(np.arange(-sps, sps + 1) / sps, seg.real, color="tab:blue", alpha=0.08)
    ax[2].set_xlabel("t / T_s"); ax[2].set_title("Göz diyagramı (QPSK-I, RRC β=0.35, Es/N0=25 dB)")
    path = _save(fig, "03_darbe_sekillendirme_spektrum.png")
    res["figure"] = path
    return res


# ===========================================================================
# 4) Dar bantlı parazit tespiti + çentik filtresi
# ===========================================================================
def exp_interference(n_sym=20000, sps=8, snr_db=14, seed=4):
    rng = np.random.default_rng(seed)
    m = get_modem("QPSK")
    beta = 0.35
    taps = flt.rrc_taps(beta, sps, 12)
    f_tone = 0.03       # örnekleme frekansına göre (faydalı bant ±0.084)
    sirs = np.arange(-10, 21, 3)
    ber_no, ber_notch, detected = [], [], []
    for sir in sirs:
        bits = rng.integers(0, 2, 2 * n_sym)
        sym = m.modulate(bits)
        x = flt.pulse_shape(sym, taps, sps)
        # sembol başına Es = 1 -> örnek başı güç 1/sps ; ton gücünü buna göre ayarla
        P_tone = (1.0 / sps) / 10 ** (sir / 10)
        tone = ch.narrowband_tone(len(x), f_tone, P_tone, rng)
        r = ch.awgn(x, snr_db, rng) + tone
        y0 = flt.matched_filter_sample(r, taps, sps, n_sym)
        ber_no.append(np.mean(m.demodulate(y0) != bits))
        f_est = flt.detect_tone(r)
        detected.append(f_est)
        rn = flt.notch_filter(r, f_est, Q=40) if f_est is not None else r
        y1 = flt.matched_filter_sample(rn, taps, sps, n_sym)
        ber_notch.append(np.mean(m.demodulate(y1) != bits))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].semilogy(sirs, np.maximum(ber_no, 1e-6), "o-", label="Parazitli (filtre yok)")
    ax[0].semilogy(sirs, np.maximum(ber_notch, 1e-6), "s-", label="Spektral tespit + çentik filtresi")
    ax[0].axhline(float(th.ber_awgn("QPSK", snr_db)), color="k", ls="--", label="Parazitsiz teori")
    ax[0].set_xlabel("SIR (dB)"); ax[0].set_ylabel("BER")
    ax[0].set_title(f"QPSK, Es/N0={snr_db} dB, bant içi ton paraziti")
    ax[0].legend()
    # PSD örneği (SIR = -5 dB)
    bits = rng.integers(0, 2, 2 * n_sym)
    x = flt.pulse_shape(m.modulate(bits), taps, sps)
    r = ch.awgn(x, snr_db, rng) + ch.narrowband_tone(len(x), f_tone, (1 / sps) / 10 ** (-5 / 10), rng)
    rn = flt.notch_filter(r, flt.detect_tone(r), Q=40)
    for sig, lab in [(r, "Alınan (parazitli)"), (rn, "Çentik sonrası")]:
        f, p = flt.psd(sig)
        ax[1].plot(f, 10 * np.log10(p), label=lab)
    ax[1].axvline(f_tone, color="r", ls=":", label="Ton frekansı")
    ax[1].set_xlim(-0.25, 0.25); ax[1].set_xlabel("Normalize frekans (f/f_s)"); ax[1].set_ylabel("PSD (dB)")
    ax[1].set_title("Spektral izleme ile parazit bastırma (SIR = -5 dB)")
    ax[1].legend()
    path = _save(fig, "04_parazit_centik_filtre.png")
    return dict(figure=path, sir_db=sirs.tolist(), ber_no_filter=ber_no, ber_notch=ber_notch,
                detected_freqs=[None if d is None else round(d, 4) for d in detected])


# ===========================================================================
# 5) Adaptif ekolayzırlar
# ===========================================================================
H_ISI = np.array([0.3482, 0.8704 * np.exp(0.5j), 0.3482 * np.exp(-1.0j)])


def _lms_original_style(r, d, L, mu, n):
    """Orijinal notebook'taki hatalı güncelleme (yanlış eşlenik + gecikmesiz referans)."""
    X = eq.regressor_matrix(r, L)
    w = np.zeros(L, dtype=complex)
    mse = np.full(n, np.nan)
    with np.errstate(all="ignore"):
        for i in range(n):
            y = np.vdot(w, X[i])
            e = d[i] - y
            w = w + mu * e * np.conj(X[i])
            mse[i] = np.abs(e) ** 2
            if not np.isfinite(mse[i]) or mse[i] > 1e6:
                mse[i:] = 1e6
                break
    return mse


def exp_equalizers(seed=5, n_runs=20, n_sym=1500, n_train=600):
    rng = np.random.default_rng(seed)
    m = get_modem("QPSK")
    C = m.constellation
    L = 11
    snr_conv = 25
    w_mmse, D, mse_mmse = eq.mmse_equalizer(H_ISI, float(ch.noise_variance(snr_conv)), L)
    algos = {
        "LMS (μ=0.02)": lambda r, s: eq.lms_equalize(r, s, C, L, 0.02, D, n_train),
        "NLMS (μ=0.3)": lambda r, s: eq.lms_equalize(r, s, C, L, 0.3, D, n_train, normalized=True),
        "RLS (λ=0.99)": lambda r, s: eq.rls_equalize(r, s, C, L, 0.99, 0.01, D, n_train),
        "DFE-NLMS (11+3)": lambda r, s: eq.dfe_equalize(r, s, C, L, 3, 0.3, D, n_train),
    }
    curves = {k: np.zeros(n_sym - D) for k in algos}
    orig = np.zeros(n_sym)
    for _ in range(n_runs):
        s = m.modulate(rng.integers(0, 2, 2 * n_sym))
        r = ch.awgn(ch.apply_multipath(s, H_ISI), snr_conv, rng)
        for k, f in algos.items():
            curves[k] += f(r, s)[1] / n_runs
        orig += _lms_original_style(r, s, L, 0.05, n_sym) / n_runs

    # BER vs SNR (statik ISI kanalı)
    snrs = np.arange(4, 25, 2)
    n_ber = 6000
    ber = {k: [] for k in ["Ekolayzırsız", "MMSE (kapalı form)", *algos.keys()]}
    for snr in snrs:
        N0 = float(ch.noise_variance(snr))
        s = m.modulate(rng.integers(0, 2, 2 * n_ber))
        bits_ref = m.demodulate(s)
        r = ch.awgn(ch.apply_multipath(s, H_ISI), snr, rng)
        # ekolayzırsız: ana yolun fazını düzelt
        k0 = int(np.argmax(np.abs(H_ISI)))
        y0 = r[k0:] / H_ISI[k0]
        ber["Ekolayzırsız"].append(np.mean(m.demodulate(y0) != bits_ref[: 2 * len(y0)]))
        wm, Dm, _ = eq.mmse_equalizer(H_ISI, N0, L)
        ym = eq.apply_fir_equalizer(r, wm, Dm)
        ym = ym / (np.vdot(wm, eq.mmse_equalizer(H_ISI, N0, L, Dm)[0]) if False else 1)
        sl = slice(n_train, len(ym))
        ber["MMSE (kapalı form)"].append(np.mean(m.demodulate(ym[sl]) != m.demodulate(s[sl])))
        for k, f in algos.items():
            y = f(r, s)[0]
            sl = slice(n_train, len(y))
            ber[k].append(np.mean(m.demodulate(y[sl]) != m.demodulate(s[sl])))

    # Zamanla değişen çok yollu kanalda takip (QPSK, 20 dB)
    fds = np.array([1e-5, 1e-4, 3e-4, 1e-3, 3e-3])
    pdp = np.sqrt(np.array([0.6, 0.3, 0.1]))
    track = {"NLMS (μ=0.3)": [], "RLS (λ=0.99)": [], "RLS (λ=0.95)": []}
    for fd in fds:
        acc = {k: 0.0 for k in track}
        for _ in range(6):
            n = 3000
            s = m.modulate(rng.integers(0, 2, 2 * n))
            Hm = ch.time_varying_multipath_gains(n, pdp, fd, rng)
            r = ch.awgn(ch.apply_time_varying_multipath(s, Hm), 20, rng)
            for k in track:
                if k.startswith("NLMS"):
                    y = eq.lms_equalize(r, s, C, L, 0.3, 5, 300, normalized=True)[0]
                else:
                    lam = 0.99 if "0.99" in k else 0.95
                    y = eq.rls_equalize(r, s, C, L, lam, 0.01, 5, 300)[0]
                acc[k] += np.mean(m.demodulate(y[300:]) != m.demodulate(s[300:len(y)])) / 6
        for k in track:
            track[k].append(acc[k])

    # Hesaplama süresi ve karmaşıklık
    s = m.modulate(rng.integers(0, 2, 4000))
    r = ch.awgn(ch.apply_multipath(s, H_ISI), 20, rng)
    timing = {}
    for k, f in algos.items():
        t0 = time.perf_counter(); f(r, s); dt = time.perf_counter() - t0
        alg = k.split()[0].split("-")[0]
        timing[k] = dict(us_per_symbol=dt / len(r) * 1e6,
                         cmul_per_symbol=eq.complexity_per_symbol(alg, L, 3))

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    win = 25
    sm = lambda v: np.convolve(v, np.ones(win) / win, "valid")
    for k, v in curves.items():
        ax[0].semilogy(sm(v), label=k)
    ax[0].semilogy(np.minimum(sm(orig), 1e6), "k:", label="Orijinal LMS (hatalı güncelleme)")
    ax[0].axhline(mse_mmse, color="gray", ls="--", label=f"Wiener MMSE sınırı ({mse_mmse:.3f})")
    ax[0].axvline(n_train - D, color="r", ls=":", lw=1)
    ax[0].text(n_train - D + 10, 2, "eğitim → karar-yönlendirmeli", color="r", fontsize=8)
    ax[0].set_ylim(1e-3, 1e2)
    ax[0].set_xlabel("Sembol"); ax[0].set_ylabel("MSE (|e|², 25-sembol ortalama)")
    ax[0].set_title(f"Yakınsama eğrileri (QPSK, Es/N0={snr_conv} dB, {n_runs} koşu)")
    ax[0].legend(fontsize=8)
    for k, v in ber.items():
        st = "k--" if k == "Ekolayzırsız" else ("s-" if "MMSE" in k else "o-")
        ax[1].semilogy(snrs, np.maximum(v, 1e-5), st, ms=4, label=k)
    ax[1].semilogy(snrs, th.ber_awgn("QPSK", snrs), "k:", label="ISI'sız AWGN teorisi")
    ax[1].set_ylim(1e-5, 0.6)
    ax[1].set_xlabel("Es/N0 (dB)"); ax[1].set_ylabel("BER")
    ax[1].set_title("Statik ISI kanalı h = [0.35, 0.87∠0.5, 0.35∠-1]")
    ax[1].legend(fontsize=8)
    for k, v in track.items():
        ax[2].loglog(fds, np.maximum(v, 1e-5), "o-", label=k)
    ax[2].set_xlabel("Normalize Doppler f_D·T_s"); ax[2].set_ylabel("BER")
    ax[2].set_title("Zamanla değişen 3 yollu kanalda takip (QPSK, 20 dB)")
    ax[2].legend(fontsize=8)
    path = _save(fig, "05_adaptif_ekolayzirlar.png")
    return dict(figure=path, mmse_delay=int(D), mmse_mse=mse_mmse,
                final_mse={k: float(np.mean(v[-300:])) for k, v in curves.items()},
                original_lms_final_mse=float(np.mean(orig[-300:])),
                ber_snr_db=snrs.tolist(), ber=ber, tracking_fd=fds.tolist(), tracking_ber=track,
                timing=timing)


# ===========================================================================
# 6) OFDM + adaptif bit yükleme
# ===========================================================================
def exp_ofdm(seed=6, n_real=200, n_ofdm=20, N=64, cp=16, L=8):
    rng = np.random.default_rng(seed)
    snrs = np.arange(0, 37, 3)
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for name, c in [("QPSK", "tab:green"), ("16QAM", "tab:red")]:
        m = get_modem(name)
        res = {k: [] for k in ["perfect", "ls", "dft_ls", "sc_noeq"]}
        for s in snrs:
            N0 = float(ch.noise_variance(s))
            err = dict.fromkeys(res, 0); nb = 0
            for _ in range(n_real):
                h = ch.exp_pdp_taps(L, 2.0, rng)
                Hf = np.fft.fft(h, N)
                pre = get_modem("QPSK").modulate(rng.integers(0, 2, 2 * N))
                bits = rng.integers(0, 2, n_ofdm * N * m.k)
                X = m.modulate(bits).reshape(n_ofdm, N)
                tx = ofdm.ofdm_modulate(np.vstack([pre[None, :], X]), cp)
                rx = ch.apply_multipath(tx, h) + ch.complex_noise(len(tx), N0, rng)
                Y = ofdm.ofdm_demodulate(rx, N, cp)
                H_ls = ofdm.ls_channel_estimate(Y[0], pre)
                H_dft = ofdm.dft_denoise_estimate(H_ls, cp)
                for k, Hh in [("perfect", Hf), ("ls", H_ls), ("dft_ls", H_dft)]:
                    err[k] += np.sum(m.demodulate((Y[1:] / Hh).reshape(-1)) != bits)
                # tek taşıyıcı, ekolayzırsız (ana yol faz/genlik düzeltmeli)
                sc = m.modulate(bits)
                rsc = ch.apply_multipath(sc, h) + ch.complex_noise(len(sc), N0, rng)
                k0 = int(np.argmax(np.abs(h)))
                ysc = rsc[k0:] / h[k0]
                err["sc_noeq"] += np.sum(m.demodulate(ysc) != bits[: len(ysc) * m.k]) * len(sc) / len(ysc)
                nb += bits.size
            for k in res:
                res[k].append(err[k] / nb)
        theo = th.ber_rayleigh(name, snrs)
        ax[0].semilogy(snrs, theo, "-", color=c, lw=2, label=f"{name} teori (Rayleigh)")
        ax[0].semilogy(snrs, np.maximum(res["perfect"], 1e-6), "o", color=c, mfc="none", label=f"{name} OFDM mükemmel CSI")
        ax[0].semilogy(snrs, np.maximum(res["ls"], 1e-6), "x--", color=c, label=f"{name} OFDM LS")
        ax[0].semilogy(snrs, np.maximum(res["dft_ls"], 1e-6), "^-.", color=c, ms=4, label=f"{name} OFDM DFT-LS")
        ax[0].semilogy(snrs, res["sc_noeq"], ":", color=c, label=f"{name} tek taşıyıcı (ekolayzırsız)")
        out[name] = {k: list(map(float, v)) for k, v in res.items()}
        out[name]["theory"] = theo.tolist()
    ax[0].set_ylim(1e-5, 0.7)
    ax[0].set_xlabel("Ortalama Es/N0 (dB)"); ax[0].set_ylabel("BER")
    ax[0].set_title(f"OFDM (N={N}, CP={cp}) – {L} yollu frekans seçici kanal")
    ax[0].legend(fontsize=7, ncol=2)

    # Adaptif bit yükleme
    table = ofdm.bit_loading_table(1e-3)
    gbar_list = np.arange(5, 36, 3)
    thr_u, thr_a, ber_u, ber_a = [], [], [], []
    eff = N / (N + cp)
    for gbar in gbar_list:
        bits_u = bits_a = err_u = err_a = 0
        for _ in range(150):
            h = ch.exp_pdp_taps(L, 2.0, rng)
            Hf = np.fft.fft(h, N)
            snr_sc = gbar + 10 * np.log10(np.abs(Hf) ** 2)
            N0 = float(ch.noise_variance(gbar))
            # tekdüze: ortalama SNR'a göre tek şema
            u = ofdm.adaptive_bit_loading([gbar], table)[0]
            # uyarlamalı: alt taşıyıcı bazında
            alloc = ofdm.adaptive_bit_loading(snr_sc, table)
            for scheme_list, kind in [([u] * N, "u"), (alloc, "a")]:
                nbits = nerr = 0
                for kidx, sname in enumerate(scheme_list):
                    if sname is None:
                        continue
                    mm = get_modem(sname)
                    b = rng.integers(0, 2, 10 * mm.k)
                    y = Hf[kidx] * mm.modulate(b) + ch.complex_noise(10, N0, rng)
                    nerr += np.sum(mm.demodulate(y / Hf[kidx]) != b)
                    nbits += b.size
                if kind == "u":
                    bits_u += nbits; err_u += nerr
                else:
                    bits_a += nbits; err_a += nerr
        thr_u.append(bits_u / (150 * 10 * N) * eff * (1 - err_u / max(bits_u, 1)))
        thr_a.append(bits_a / (150 * 10 * N) * eff * (1 - err_a / max(bits_a, 1)))
        ber_u.append(err_u / max(bits_u, 1)); ber_a.append(err_a / max(bits_a, 1))
    ax[1].plot(gbar_list, thr_a, "o-", label="Uyarlamalı bit yükleme")
    ax[1].plot(gbar_list, thr_u, "s-", label="Tekdüze modülasyon (ortalama SNR'a göre)")
    ax[1].set_xlabel("Ortalama SNR (dB)"); ax[1].set_ylabel("Verim (b/s/Hz, CP dahil)")
    ax[1].set_title("OFDM spektral verimliliği")
    ax2 = ax[1].twinx()
    ax2.semilogy(gbar_list, np.maximum(ber_a, 1e-6), "o:", color="tab:blue", alpha=0.6)
    ax2.semilogy(gbar_list, np.maximum(ber_u, 1e-6), "s:", color="tab:orange", alpha=0.6)
    ax2.set_ylabel("BER (noktalı)")
    ax2.axhline(1e-3, color="gray", ls="--", lw=0.8)
    ax2.grid(False)
    ax[1].legend(loc="upper left", fontsize=8)
    # tek gerçekleşme örneği
    h = ch.exp_pdp_taps(L, 2.0, np.random.default_rng(42))
    Hf = np.fft.fft(h, N)
    snr_sc = 20 + 10 * np.log10(np.abs(Hf) ** 2)
    alloc = ofdm.adaptive_bit_loading(snr_sc, table)
    kbits = [0 if a is None else get_modem(a).k for a in alloc]
    ax[2].bar(np.arange(N), kbits, color="tab:purple", alpha=0.6, label="Atanan bit/sembol")
    ax3 = ax[2].twinx()
    ax3.plot(np.arange(N), snr_sc, "k-", label="Alt taşıyıcı SNR (dB)")
    for thr, nm, k in table:
        ax3.axhline(thr, color="gray", ls=":", lw=0.7)
        ax3.text(N - 0.5, thr, nm, fontsize=7, va="bottom", ha="right")
    ax3.grid(False)
    ax[2].set_xlabel("Alt taşıyıcı"); ax[2].set_ylabel("bit / sembol"); ax3.set_ylabel("SNR (dB)")
    ax[2].set_title("Uyarlamalı bit yükleme örneği (ortalama SNR 20 dB)")
    path = _save(fig, "06_ofdm_bit_yukleme.png")
    out.update(figure=path, bitloading=dict(snr_db=gbar_list.tolist(), throughput_adaptive=thr_a,
                                            throughput_uniform=thr_u, ber_adaptive=ber_a, ber_uniform=ber_u))
    return out


# ===========================================================================
# 7) ML tabanlı akıllı AMC
# ===========================================================================
def build_ml_selectors(seed=0):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return [
        amc.MLSelector(make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")), "SVM (RBF) sınıflandırıcı"),
        amc.MLSelector(RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
                       "Rastgele Orman sınıflandırıcı"),
        amc.MLSelector(make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                                                     early_stopping=True, random_state=seed)),
                       "Sinir Ağı (MLP) sınıflandırıcı"),
        amc.MLSelector(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed),
                       "Rastgele Orman goodput regresörü", kind="reg"),
        amc.MLSelector(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=800,
                                                                    early_stopping=True, random_state=seed)),
                       "Sinir Ağı (MLP) goodput regresörü", kind="reg"),
    ]


def load_or_generate_dataset(n_samples=12000, seed=0, n_jobs=4, force=False):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "amc_dataset.npz")
    if os.path.exists(path) and not force:
        d = dict(np.load(path))
        if len(d["X"]) >= n_samples:
            return d, path
    t0 = time.time()
    d = amc.generate_dataset(n_samples, seed=seed, n_jobs=n_jobs)
    d["feature_names"] = np.array(amc.FEATURE_NAMES)
    d["mcs_names"] = np.array(amc.MCS_NAMES)
    d["env_columns"] = np.array(["snr_db", "K_db(-99=Rayleigh,99=AWGN)", "fd_norm", "sir_db(99=yok)"])
    np.savez_compressed(path, **d)
    print(f"  veri seti üretildi: {n_samples} örnek, {time.time() - t0:.1f} s -> {path}")
    return d, path


def exp_amc_ml(n_samples=12000, seed=0, n_jobs=4):
    d, dpath = load_or_generate_dataset(n_samples, seed, n_jobs)
    X, G, B, P, E = d["X"], d["goodput"], d["ber"], d["per"], d["env"]
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    i_tr, i_va, i_te = perm[: int(0.7 * n)], perm[int(0.7 * n): int(0.85 * n)], perm[int(0.85 * n):]

    baselines = [amc.FixedSelector("BPSK"), amc.FixedSelector("16QAM"), amc.OriginalRuleSelector(),
                 amc.ThresholdSelector(1e-3, 0.0), amc.ThresholdSelector(1e-3, 3.0)]
    mls = build_ml_selectors(seed)
    val_scores, fit_times = {}, {}
    for s in mls:
        t0 = time.time()
        s.fit(X[i_tr], G[i_tr])
        fit_times[s.name] = time.time() - t0
        val_scores[s.name] = amc.evaluate_selection(s.select(X[i_va]), G[i_va], B[i_va], P[i_va])["goodput"]
    best = max(mls, key=lambda s: val_scores[s.name])

    table = {}
    for s in baselines + mls:
        ev = amc.evaluate_selection(s.select(X[i_te]), G[i_te], B[i_te], P[i_te])
        ev.pop("per_frame_goodput")
        table[s.name] = ev
    oidx = amc.best_mcs_labels(G[i_te])
    ev = amc.evaluate_selection(oidx, G[i_te], B[i_te], P[i_te]); ev.pop("per_frame_goodput")
    table["Kahin (Oracle)"] = ev

    # karar gecikmesi (tek örnek çıkarım süresi)
    lat = {}
    for s in mls:
        x1 = X[i_te[:1]]
        s.select(x1)
        t0 = time.perf_counter()
        for _ in range(20):
            s.select(x1)
        lat[s.name] = (time.perf_counter() - t0) / 20 * 1e3

    # model kaydı
    os.makedirs(os.path.join(RESULTS, "models"), exist_ok=True)
    mpath = os.path.join(RESULTS, "models", "amc_best_model.pkl")
    with open(mpath, "wb") as f:
        pickle.dump(dict(model=best.model, kind=best.kind, name=best.name,
                         feature_names=amc.FEATURE_NAMES, mcs_names=amc.MCS_NAMES), f)

    # ---- Figürler
    thr = amc.ThresholdSelector(1e-3, 0.0)
    thr3 = amc.ThresholdSelector(1e-3, 3.0)
    orig = amc.OriginalRuleSelector()
    strategies = [(orig, "tab:gray"), (thr, "tab:orange"), (thr3, "tab:brown"), (best, "tab:blue")]
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    te_snr, te_fd = E[i_te, 0], E[i_te, 2]
    snr_bins = np.arange(-6, 37, 4)
    fd_bins = np.logspace(-5, np.log10(3e-2), 8)

    def binned(vals, key, bins):
        idx = np.digitize(key, bins) - 1
        return np.array([vals[idx == b].mean() if np.any(idx == b) else np.nan for b in range(len(bins) - 1)])

    ctr = (snr_bins[:-1] + snr_bins[1:]) / 2
    fctr = np.sqrt(fd_bins[:-1] * fd_bins[1:])
    r = np.arange(len(i_te))
    gor = G[i_te].max(axis=1)
    for s, c in strategies:
        g = G[i_te][r, s.select(X[i_te])]
        ax[0, 0].plot(ctr, binned(g, te_snr, snr_bins), "o-", color=c, label=s.name)
        ax[0, 1].semilogx(fctr, binned(g, te_fd, fd_bins), "o-", color=c, label=s.name)
    ax[0, 0].plot(ctr, binned(gor, te_snr, snr_bins), "k--", label="Kahin (Oracle)")
    ax[0, 1].semilogx(fctr, binned(gor, te_fd, fd_bins), "k--", label="Kahin (Oracle)")
    ax[0, 0].plot(ctr, np.minimum(th.shannon_capacity(ctr), 8), ":", color="purple", label="Shannon (AWGN)")
    ax[0, 0].set_xlabel("Gerçek ortalama SNR (dB)"); ax[0, 0].set_ylabel("Goodput (b/s/Hz)")
    ax[0, 0].set_title("Test kümesi: SNR'a göre ortalama goodput")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].set_xlabel("Normalize Doppler f_D·T_s"); ax[0, 1].set_ylabel("Goodput (b/s/Hz)")
    ax[0, 1].set_title("Test kümesi: Doppler'e (kullanıcı hızına) göre goodput")
    ax[0, 1].legend(fontsize=8)

    # Strateji karşılaştırma çubukları
    names = list(table.keys())
    gp = [table[k]["goodput"] for k in names]
    pr = [table[k]["per"] for k in names]
    y = np.arange(len(names))
    colors = ["tab:blue" if k == best.name else ("k" if "Kahin" in k else "tab:gray") for k in names]
    ax[1, 0].barh(y, gp, color=colors, alpha=0.8)
    for yi, (g_, p_) in enumerate(zip(gp, pr)):
        ax[1, 0].text(g_ + 0.03, yi, f"{g_:.2f} b/s/Hz | PER {p_ * 100:.1f}%", va="center", fontsize=8)
    ax[1, 0].set_yticks(y); ax[1, 0].set_yticklabels(names, fontsize=8)
    ax[1, 0].invert_yaxis()
    ax[1, 0].set_xlim(0, max(gp) * 1.45)
    ax[1, 0].set_xlabel("Ortalama goodput (b/s/Hz)")
    ax[1, 0].set_title("Seçici stratejilerin karşılaştırması (test kümesi)")

    # Öznitelik önemi (RF sınıflandırıcı)
    rf = [s for s in mls if s.name.startswith("Rastgele Orman s")][0].model
    imp = rf.feature_importances_
    ax[1, 1].bar(amc.FEATURE_NAMES, imp, color="tab:green", alpha=0.8)
    ax[1, 1].set_ylabel("Önem (Gini)")
    ax[1, 1].set_title("Hangi gözlemler karar için önemli? (RF)")
    path = _save(fig, "07_ml_amc_karsilastirma.png")

    # Karışıklık matrisi (en iyi model)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(amc.best_mcs_labels(G[i_te]), best.select(X[i_te]), labels=range(len(amc.MCS_NAMES)))
    fig2, ax2 = plt.subplots(figsize=(8.5, 7.5))
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax2.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax2.set_xticks(range(len(amc.MCS_NAMES))); ax2.set_xticklabels(amc.MCS_NAMES, rotation=60, fontsize=8)
    ax2.set_yticks(range(len(amc.MCS_NAMES))); ax2.set_yticklabels(amc.MCS_NAMES, fontsize=8)
    ax2.set_xlabel("Seçilen MCS"); ax2.set_ylabel("En iyi (kahin) MCS")
    ax2.set_title(f"Karışıklık matrisi – {best.name}")
    ax2.grid(False)
    fig2.colorbar(im, ax=ax2, fraction=0.046)
    path2 = _save(fig2, "08_ml_karisiklik_matrisi.png")

    return dict(figure=path, figure_cm=path2, dataset=dpath, model=mpath, n_samples=int(n),
                split=dict(train=len(i_tr), val=len(i_va), test=len(i_te)),
                val_goodput=val_scores, fit_time_s=fit_times, inference_ms=lat, best=best.name,
                test_table=table, _best_selector=best)


# ===========================================================================
# 8) Hareketli kullanıcı senaryosu (gecikme / enerji dahil)
# ===========================================================================
def exp_mobility(best_selector, sc: amc.ScenarioConfig | None = None, seed=11):
    sc = sc or amc.ScenarioConfig()
    envs, info = amc.mobility_scenario(sc)
    selectors = [amc.FixedSelector("BPSK"), amc.FixedSelector("16QAM"), amc.OriginalRuleSelector(),
                 amc.ThresholdSelector(1e-3, 0.0), amc.ThresholdSelector(1e-3, 3.0), best_selector]
    res, raw = amc.run_scenario(envs, selectors, seed=seed)
    cfg = amc.FrameConfig()
    Rs = sc.symbol_rate
    summary = {}
    for k, v in res.items():
        g = v["goodput"]
        summary[k] = dict(
            goodput_bps_hz=g,
            throughput_kbps=g * Rs / 1e3,
            per=v["per"], ber=v["ber"], oracle_ratio=v["oracle_ratio"],
            energy_uJ_per_bit=sc.p_tx_w / max(g * Rs, 1e-9) * 1e6,
            time_1kB_ms=8000 / max(g * Rs, 1e-9) * 1e3,
            mcs_switches=int(np.sum(np.diff(v["idx"]) != 0)),
        )

    t = np.arange(sc.n_frames)
    frame_ms = cfg.T / Rs * 1e3
    fig, ax = plt.subplots(4, 1, figsize=(14, 15), sharex=True)
    ax[0].plot(t, info["snr_db"], color="tab:blue", label="Ortalama SNR (dB)")
    ax[0].set_ylabel("SNR (dB)", color="tab:blue")
    a2 = ax[0].twinx()
    a2.plot(t, info["speed_kmh"], color="tab:red", label="Hız (km/h)")
    a2.set_ylabel("Hız (km/h)", color="tab:red"); a2.grid(False)
    for lo, hi in [(140, 180), (330, 360)]:
        ax[0].axvspan(lo, hi, color="orange", alpha=0.2)
    ax[0].text(142, ax[0].get_ylim()[1] * 0.9, "parazit", fontsize=8)
    ax[0].set_title(f"Hareketli kullanıcı senaryosu (çerçeve = {frame_ms:.1f} ms, R_s = {Rs / 1e3:.0f} kBd)")
    show = ["Kahin (Oracle)", best_selector.name, "Eşik (AWGN tablosu)"]
    stl = {"Kahin (Oracle)": ("k", 2.2, 0.35), best_selector.name: ("tab:blue", 1.3, 1),
           "Eşik (AWGN tablosu)": ("tab:orange", 1.0, 0.9)}
    for k in show:
        c, lw, al = stl[k]
        ax[1].step(t, res[k]["idx"], where="mid", color=c, lw=lw, alpha=al, label=k)
    ax[1].set_yticks(range(len(amc.MCS_NAMES))); ax[1].set_yticklabels(amc.MCS_NAMES, fontsize=7)
    ax[1].set_title("Seçilen MCS"); ax[1].legend(fontsize=8, loc="upper right")
    win = 15
    sm = lambda v: np.convolve(v, np.ones(win) / win, "same")
    pal = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, (k, v) in enumerate(res.items()):
        ls = "--" if "Kahin" in k else "-"
        lw = 2.2 if k == best_selector.name else 1.1
        ax[2].plot(t, sm(v["per_frame_goodput"]), ls, lw=lw, color="k" if "Kahin" in k else pal[i], label=k)
        ax[3].plot(t, np.cumsum(v["per_frame_goodput"]) * cfg.T * Rs / Rs / 1e3, ls, lw=lw,
                   color="k" if "Kahin" in k else pal[i], label=k)
    ax[2].set_ylabel("Goodput (b/s/Hz)"); ax[2].set_title(f"Anlık goodput ({win} çerçeve kayan ortalama)")
    ax[2].legend(fontsize=7, ncol=2)
    ax[3].set_ylabel("Toplam iletilen bilgi (kbit)"); ax[3].set_xlabel("Çerçeve")
    ax[3].set_title("Kümülatif başarıyla iletilen veri")
    path = _save(fig, "09_hareketli_kullanici_senaryosu.png")
    return dict(figure=path, summary=summary, frame_ms=frame_ms,
                scenario=dict(n_frames=sc.n_frames, fc_ghz=sc.fc_hz / 1e9, symbol_rate_kbd=Rs / 1e3,
                              p_tx_dbm=10 * np.log10(sc.p_tx_w * 1e3)))


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save_summary(results: dict, name="summary.json"):
    os.makedirs(RESULTS, exist_ok=True)
    p = os.path.join(RESULTS, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(results), f, ensure_ascii=False, indent=2)
    return p
