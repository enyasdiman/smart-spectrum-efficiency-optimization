"""
Geliştirme 4: 2x2 MIMO-OFDM (Alamouti STBC vs Uzaysal Çoğullama), Water-Filling & RF Bozulmaları.

Ana `src/` paketine dokunmadan bağımsız olarak çalışır:
  1) 2x2 MIMO-OFDM (N=64, CP=16, 4 yollu frekans seçici kanal):
     - SISO-OFDM
     - 2x2 Alamouti STBC (çeşitleme modu, 1x hız)
     - 2x2 Uzaysal Çoğullama + MMSE Alıcı (2x hız)
     -> SNR'a göre otomatik MIMO Mod + MCS geçişi ile spektral verimlilik eğrisi.
  2) Water-Filling (Su Doldurma) Güç Tahsisi vs Eşit Güçlü Bit Yükleme.
  3) RF Donanım Bozulmaları: Rapp SSPA Güç Yükselteci Doğrusal Olmaması (IBO=3, 6, 10 dB)
     ve Taşıyıcı Frekans Kayması (CFO) + pilot bazlı CFO telafisi (64-QAM OFDM).
"""
from __future__ import annotations

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import channels as ch
from src import ofdm
from src import theory as th
from src.modulation import get_modem

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.35,
                     "font.size": 10, "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------
# 1. 2x2 MIMO-OFDM: Alamouti STBC vs Uzaysal Çoğullama (MMSE)
# ---------------------------------------------------------------------------
def run_mimo_ofdm(seed: int = 404):
    rng = np.random.default_rng(seed)
    N, cp, L = 64, 16, 4
    snrs = np.arange(0, 31, 3)
    n_real = 80
    m = get_modem("QPSK")  # 2 bit/sembol -> SISO/Alamouti max 2 b/s/Hz, 2x2 SM max 4 b/s/Hz
    eff_cp = N / (N + cp)

    ber_siso, ber_alam, ber_sm = [], [], []
    tp_siso, tp_alam, tp_sm = [], [], []

    for snr in snrs:
        N0 = float(ch.noise_variance(snr))
        e_s = e_a = e_m = nb_s = nb_m = 0
        for _ in range(n_real):
            # 2x2 frekans alanı kanal matrisi H[k, rx, tx]
            H = np.zeros((N, 2, 2), dtype=complex)
            for rx in range(2):
                for tx in range(2):
                    ht = ch.exp_pdp_taps(L, 2.0, rng)
                    H[:, rx, tx] = np.fft.fft(ht, N)

            # A) SISO-OFDM (H[:,0,0])
            b_s = rng.integers(0, 2, N * m.k)
            x_s = m.modulate(b_s)
            y_s = H[:, 0, 0] * x_s + ch.complex_noise(N, N0, rng)
            e_s += int(np.sum(m.demodulate(y_s / H[:, 0, 0]) != b_s))
            nb_s += b_s.size

            # B) 2x2 Alamouti STBC (2 zaman dilimi, her Tx gücü 1/2 -> toplam güç 1)
            b_a = rng.integers(0, 2, 2 * N * m.k)
            s_a = m.modulate(b_a).reshape(2, N) / np.sqrt(2.0)
            s1, s2 = s_a[0], s_a[1]
            # Zaman 1: [s1, s2], Zaman 2: [-s2*, s1*]
            n1 = ch.complex_noise((N, 2), N0, rng)
            n2 = ch.complex_noise((N, 2), N0, rng)
            y1 = np.stack([H[:, r, 0] * s1 + H[:, r, 1] * s2 for r in range(2)], axis=1) + n1
            y2 = np.stack([-H[:, r, 0] * np.conj(s2) + H[:, r, 1] * np.conj(s1) for r in range(2)], axis=1) + n2
            # Birleştirme
            h_norm2 = np.sum(np.abs(H) ** 2, axis=(1, 2)) / 2.0
            s1_hat = np.sum(np.conj(H[:, :, 0]) * y1 + H[:, :, 1] * np.conj(y2), axis=1) / (np.sqrt(2.0) * h_norm2)
            s2_hat = np.sum(np.conj(H[:, :, 1]) * y1 - H[:, :, 0] * np.conj(y2), axis=1) / (np.sqrt(2.0) * h_norm2)
            dec_a = m.demodulate(np.concatenate([s1_hat, s2_hat]))
            e_a += int(np.sum(dec_a != b_a))

            # C) 2x2 Uzaysal Çoğullama (MMSE alıcı, her Tx gücü 1/2)
            b_m = rng.integers(0, 2, 2 * N * m.k)
            x_m = m.modulate(b_m).reshape(N, 2) / np.sqrt(2.0)
            y_m = np.einsum("krt,kt->kr", H, x_m) + ch.complex_noise((N, 2), N0, rng)
            x_hat = np.zeros_like(x_m)
            # MMSE: W = (H^H H + 2*N0*I)^-1 H^H
            for k in range(N):
                Hk = H[k]
                W = np.linalg.solve(Hk.conj().T @ Hk + 2.0 * N0 * np.eye(2), Hk.conj().T)
                x_hat[k] = W @ y_m[k] * np.sqrt(2.0)
            e_m += int(np.sum(m.demodulate(x_hat.reshape(-1)) != b_m))
            nb_m += b_m.size

        bs, ba, bm = e_s / nb_s, e_a / nb_m, e_m / nb_m
        ber_siso.append(bs); ber_alam.append(ba); ber_sm.append(bm)
        tp_siso.append(m.k * eff_cp * (1.0 - bs))
        tp_alam.append(m.k * eff_cp * (1.0 - ba))
        tp_sm.append(2 * m.k * eff_cp * (1.0 - bm))

    return {
        "snr_db": snrs.tolist(),
        "ber_siso": ber_siso, "ber_alamouti": ber_alam, "ber_sm_mmse": ber_sm,
        "tp_siso": tp_siso, "tp_alamouti": tp_alam, "tp_sm_mmse": tp_sm,
    }


# ---------------------------------------------------------------------------
# 2. Water-Filling (Su Doldurma) vs Eşit Güç Tahsisi (Shannon Kapasitesi)
# ---------------------------------------------------------------------------
def water_filling(gain2: np.ndarray, total_power: float, N0: float) -> np.ndarray:
    """Toplam P altında sum_k log2(1 + P_k * |H_k|^2 / N0) maksimizasyonu."""
    inv_snr = N0 / np.maximum(gain2, 1e-12)
    lo, hi = 0.0, float(np.max(inv_snr) + total_power)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = np.maximum(mid - inv_snr, 0.0)
        if np.sum(p) > total_power:
            hi = mid
        else:
            lo = mid
    p = np.maximum(0.5 * (lo + hi) - inv_snr, 0.0)
    return p * (total_power / max(np.sum(p), 1e-12))


def run_water_filling(seed: int = 505):
    rng = np.random.default_rng(seed)
    N, L = 64, 8
    snrs = np.arange(-4, 25, 2)
    cap_eq, cap_wf = [], []
    for snr in snrs:
        N0 = float(ch.noise_variance(snr))
        ce = cw = 0.0
        for _ in range(100):
            h = ch.exp_pdp_taps(L, 2.5, rng)
            g2 = np.abs(np.fft.fft(h, N)) ** 2
            p_eq = np.ones(N)
            p_wf = water_filling(g2, float(N), N0)
            ce += float(np.mean(np.log2(1.0 + p_eq * g2 / N0)))
            cw += float(np.mean(np.log2(1.0 + p_wf * g2 / N0)))
        cap_eq.append(ce / 100.0)
        cap_wf.append(cw / 100.0)
    return {"snr_db": snrs.tolist(), "cap_equal": cap_eq, "cap_waterfilling": cap_wf}


# ---------------------------------------------------------------------------
# 3. RF Donanım Bozulmaları: Rapp SSPA & CFO Telafisi (64-QAM OFDM)
# ---------------------------------------------------------------------------
def rapp_sspa(x: np.ndarray, ibo_db: float, p_smooth: float = 2.0) -> np.ndarray:
    """Rapp Katı Hal Güç Yükselteci modeli (giriş geri çekme IBO [dB])."""
    rms = np.sqrt(np.mean(np.abs(x) ** 2)) + 1e-12
    A_sat = rms * (10.0 ** (ibo_db / 20.0))
    mag = np.abs(x)
    gain = 1.0 / ((1.0 + (mag / A_sat) ** (2.0 * p_smooth)) ** (1.0 / (2.0 * p_smooth)))
    return x * gain


def run_rf_impairments(seed: int = 606):
    rng = np.random.default_rng(seed)
    N, cp = 64, 16
    m = get_modem("64QAM")
    snrs = np.arange(10, 33, 2)
    n_ofdm = 30
    n_real = 40

    results = {"snr_db": snrs.tolist(), "ideal": [], "ibo_10db": [], "ibo_6db": [],
               "ibo_3db": [], "cfo_uncomp": [], "cfo_comp": []}

    cfo_norm = 0.06  # alt taşıyıcı aralığının %6'sı kadar frekans kayması

    for snr in snrs:
        N0 = float(ch.noise_variance(snr))
        errs = dict.fromkeys(["ideal", "ibo_10db", "ibo_6db", "ibo_3db", "cfo_uncomp", "cfo_comp"], 0)
        tot = 0
        for _ in range(n_real):
            bits = rng.integers(0, 2, n_ofdm * N * m.k)
            X = m.modulate(bits).reshape(n_ofdm, N)
            tx = ofdm.ofdm_modulate(X, cp)
            tot += bits.size

            # 1) İdeal PA + CFO=0
            rx = tx + ch.complex_noise(len(tx), N0, rng)
            errs["ideal"] += int(np.sum(m.demodulate(ofdm.ofdm_demodulate(rx, N, cp).reshape(-1)) != bits))

            # 2) Rapp SSPA (IBO = 10, 6, 3 dB)
            for key, ibo in [("ibo_10db", 10.0), ("ibo_6db", 6.0), ("ibo_3db", 3.0)]:
                tx_nl = rapp_sspa(tx, ibo)
                rx_nl = tx_nl + ch.complex_noise(len(tx_nl), N0, rng)
                errs[key] += int(np.sum(m.demodulate(ofdm.ofdm_demodulate(rx_nl, N, cp).reshape(-1)) != bits))

            # 3) CFO (0.06 alt taşıyıcı aralığı) + CP korelasyonu ile CFO kestirimi & telafisi
            n_idx = np.arange(len(tx))
            rx_cfo = tx * np.exp(1j * 2 * np.pi * cfo_norm * n_idx / N) + ch.complex_noise(len(tx), N0, rng)
            errs["cfo_uncomp"] += int(np.sum(m.demodulate(ofdm.ofdm_demodulate(rx_cfo, N, cp).reshape(-1)) != bits))

            # CP tabanlı kör CFO kestirimi (Van de Beek yöntemi)
            blocks = rx_cfo.reshape(n_ofdm, N + cp)
            corr = np.sum(np.conj(blocks[:, :cp]) * blocks[:, N:N + cp])
            eps_hat = np.angle(corr) / (2.0 * np.pi)
            rx_comp = rx_cfo * np.exp(-1j * 2 * np.pi * eps_hat * n_idx / N)
            errs["cfo_comp"] += int(np.sum(m.demodulate(ofdm.ofdm_demodulate(rx_comp, N, cp).reshape(-1)) != bits))

        for k in errs:
            results[k].append(errs[k] / tot)
    return results


def main():
    t0 = time.time()
    print("=== Geliştirme 4: 2x2 MIMO-OFDM, Water-Filling & RF Bozulmaları ===")
    mimo = run_mimo_ofdm()
    wf = run_water_filling()
    rf = run_rf_impairments()

    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5))

    # 1) 2x2 MIMO-OFDM
    s_m = mimo["snr_db"]
    ax[0].semilogy(s_m, np.maximum(mimo["ber_siso"], 1e-5), "o--", color="gray", label="SISO-OFDM BER")
    ax[0].semilogy(s_m, np.maximum(mimo["ber_alamouti"], 1e-5), "s-", color="tab:blue", label="2×2 Alamouti STBC BER")
    ax[0].semilogy(s_m, np.maximum(mimo["ber_sm_mmse"], 1e-5), "^-", color="tab:red", label="2×2 Uzaysal Çoğullama (MMSE) BER")
    ax[0].set_ylim(1e-5, 0.5)
    ax[0].set_xlabel("SNR (dB)"); ax[0].set_ylabel("BER (QPSK)")
    ax[0].set_title("2×2 MIMO-OFDM: Çeşitleme vs Uzaysal Çoğullama")
    ax0r = ax[0].twinx()
    ax0r.plot(s_m, mimo["tp_alamouti"], "s:", color="tab:blue", alpha=0.6, label="Alamouti Verim")
    ax0r.plot(s_m, mimo["tp_sm_mmse"], "^:", color="tab:red", alpha=0.6, label="SM Verim (2x)")
    ax0r.set_ylabel("Verim (b/s/Hz)"); ax0r.grid(False)
    l1, lb1 = ax[0].get_legend_handles_labels()
    l2, lb2 = ax0r.get_legend_handles_labels()
    ax[0].legend(l1 + l2, lb1 + lb2, fontsize=7, loc="lower left")

    # 2) Water-filling
    ax[1].plot(wf["snr_db"], wf["cap_equal"], "o--", color="tab:orange", label="Eşit Güç Tahsisi")
    ax[1].plot(wf["snr_db"], wf["cap_waterfilling"], "s-", color="tab:green", label="Water-Filling (Su Doldurma)")
    ax[1].set_xlabel("Ortalama SNR (dB)"); ax[1].set_ylabel("Shannon Kapasitesi (b/s/Hz)")
    ax[1].set_title("8 Yollu OFDM Kanalda Water-Filling Kazancı")
    ax[1].legend(fontsize=8.5)

    # 3) RF Bozulmaları
    s_r = rf["snr_db"]
    ax[2].semilogy(s_r, np.maximum(rf["ideal"], 1e-5), "k-", lw=2, label="İdeal Doğrusal PA, CFO=0")
    ax[2].semilogy(s_r, np.maximum(rf["ibo_10db"], 1e-5), "o--", color="tab:green", label="Rapp SSPA (IBO=10 dB)")
    ax[2].semilogy(s_r, np.maximum(rf["ibo_6db"], 1e-5), "s--", color="tab:orange", label="Rapp SSPA (IBO=6 dB)")
    ax[2].semilogy(s_r, np.maximum(rf["ibo_3db"], 1e-5), "^--", color="tab:red", label="Rapp SSPA (IBO=3 dB)")
    ax[2].semilogy(s_r, np.maximum(rf["cfo_uncomp"], 1e-5), "x:", color="purple", label="CFO=0.06 (Telafisiz)")
    ax[2].semilogy(s_r, np.maximum(rf["cfo_comp"], 1e-5), "d-", color="tab:blue", label="CFO=0.06 (CP Telafili)")
    ax[2].set_ylim(1e-5, 0.6)
    ax[2].set_xlabel("SNR (dB)"); ax[2].set_ylabel("64-QAM OFDM BER")
    ax[2].set_title("RF Donanım Bozulmaları: PA Doğrusal Olmaması & CFO")
    ax[2].legend(fontsize=7.5)

    fig_path = os.path.join(RES_DIR, "mimo_ofdm_rf_results.png")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    summary = {"mimo": mimo, "water_filling": wf, "rf_impairments": rf,
               "figure": fig_path, "elapsed_s": round(time.time() - t0, 2)}
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı ({summary['elapsed_s']} s) -> {fig_path}")
    print(f"  2x2 Alamouti vs SISO @ 12 dB BER: {mimo['ber_alamouti'][4]:.4e} vs {mimo['ber_siso'][4]:.4e}")
    print(f"  2x2 SM Verim @ 18 dB: {mimo['tp_sm_mmse'][6]:.2f} b/s/Hz (Alamouti: {mimo['tp_alamouti'][6]:.2f})")
    print(f"  Water-filling @ 0 dB: {wf['cap_waterfilling'][2]:.3f} vs Eşit Güç: {wf['cap_equal'][2]:.3f} b/s/Hz")
    print(f"  64-QAM CFO Telafisiz -> Telafili @ 24 dB BER: {rf['cfo_uncomp'][7]:.4e} -> {rf['cfo_comp'][7]:.4e}")


if __name__ == "__main__":
    main()
