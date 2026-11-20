"""
Geliştirme 5: Etkileşimli Canlı Spektrum & AMC Simülatörü.

Kullanıcıların SNR, Doppler hızı, dar bantlı parazit (SIR), RRC roll-off (beta)
ve çentik filtresi ayarlarını kaydırıcılarla değiştirerek:
  - ML (Rastgele Orman) / Eşik seçicinin anlık seçtiği MCS'yi,
  - Alınan takımyıldız diyagramını (constellation),
  - Spektrum yoğunluğunu (PSD) ve parazit bastırmayı,
  - RRC göz diyagramını ve anlık BER / Goodput metriklerini
canlı olarak gözlemlemesini sağlar.

Kullanım:
    python live_spectrum_simulator.py            # Etkileşimli pencereyi açar
    python live_spectrum_simulator.py --preview  # Önizleme PNG kaydeder ve çıkar
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import matplotlib
if "--preview" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import amc
from src import channels as ch
from src import filters as flt
from src.modulation import get_modem

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)


def load_ml_selector():
    rf_path = os.path.join(ROOT, "results", "models", "amc_best_model.pkl")
    if os.path.exists(rf_path):
        with open(rf_path, "rb") as f:
            pkg = pickle.load(f)
        return amc.MLSelector(pkg["model"], pkg["name"], kind=pkg["kind"])
    return amc.ThresholdSelector(1e-3, 3.0)


def simulate_step(snr_db: float, fd_norm: float, sir_db: float, beta: float, use_notch: bool, selector):
    rng = np.random.default_rng(77)
    cfg = amc.FrameConfig()
    env = amc.LinkEnv(snr_db=snr_db, K_db=6.0 if snr_db > 15 else None, fd_norm=fd_norm,
                      sir_db=sir_db if sir_db < 25 else None)
    r_pair = amc.simulate_frame_pair(env, rng, cfg)
    feat = r_pair["features"]
    idx_ml = int(selector.select(feat[None, :])[0])
    mcs = amc.MCS_TABLE[idx_ml]

    # Seçilen modülasyonla darbe şekillendirme + ton paraziti gösterimi
    m_vis = get_modem("QPSK" if mcs.mod == "BFSK" else mcs.mod)
    n_sym = 1500
    sps = 8
    bits = rng.integers(0, 2, n_sym * m_vis.k)
    sym = m_vis.modulate(bits)
    taps = flt.rrc_taps(beta, sps, 10)
    tx = flt.pulse_shape(sym, taps, sps)

    rx = ch.awgn(tx, snr_db, rng)
    f_tone = 0.04
    if sir_db < 25.0:
        P_tone = (1.0 / sps) / (10.0 ** (sir_db / 10.0))
        rx = rx + ch.narrowband_tone(len(rx), f_tone, P_tone, rng)

    f_raw, p_raw = flt.psd(rx)
    if use_notch and sir_db < 25.0:
        f_est = flt.detect_tone(rx)
        rx_f = flt.notch_filter(rx, f_est, Q=35.0) if f_est is not None else rx
    else:
        rx_f = rx
    f_flt, p_flt = flt.psd(rx_f)

    rx_sym = flt.matched_filter_sample(rx_f, taps, sps, n_sym)
    ber_vis = float(np.mean(m_vis.demodulate(rx_sym) != bits))

    # Göz diyagramı verisi
    mf_wave = np.convolve(rx_f[: 350 * sps], taps[::-1])
    d = len(taps) - 1

    return {
        "mcs": mcs,
        "goodput_frame": float(r_pair["goodput"][idx_ml]),
        "per_frame": float(r_pair["per"][idx_ml]),
        "ber_vis": ber_vis,
        "rx_sym": rx_sym,
        "f_raw": f_raw, "p_raw": p_raw,
        "f_flt": f_flt, "p_flt": p_flt,
        "mf_wave": mf_wave, "d": d, "sps": sps,
        "feat": feat,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Önizleme görseli kaydedip çıkar.")
    args = parser.parse_args()

    selector = load_ml_selector()
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(f"Akıllı Spektrum Verimliliği Canlı Simülatörü — Seçici: {selector.name}",
                 fontsize=13, fontweight="bold")

    ax_const = fig.add_axes([0.06, 0.36, 0.27, 0.52])
    ax_psd = fig.add_axes([0.39, 0.36, 0.27, 0.52])
    ax_eye = fig.add_axes([0.72, 0.36, 0.25, 0.52])
    ax_info = fig.add_axes([0.06, 0.23, 0.91, 0.08])
    ax_info.axis("off")

    ax_snr = fig.add_axes([0.15, 0.16, 0.55, 0.025])
    ax_fd = fig.add_axes([0.15, 0.12, 0.55, 0.025])
    ax_sir = fig.add_axes([0.15, 0.08, 0.55, 0.025])
    ax_beta = fig.add_axes([0.15, 0.04, 0.55, 0.025])
    ax_chk = fig.add_axes([0.75, 0.06, 0.20, 0.11])

    s_snr = Slider(ax_snr, "SNR (dB)", -2.0, 32.0, valinit=18.0, valstep=1.0)
    s_fd = Slider(ax_fd, "Doppler (1e-3)", 0.1, 15.0, valinit=1.0, valstep=0.2)
    s_sir = Slider(ax_sir, "Ton Paraziti SIR (dB)", -10.0, 26.0, valinit=0.0, valstep=1.0)
    s_beta = Slider(ax_beta, "RRC Roll-off β", 0.15, 0.95, valinit=0.35, valstep=0.05)
    chk = CheckButtons(ax_chk, ["Çentik Filtresi Aktif"], [True])

    def redraw(_=None):
        use_notch = chk.get_status()[0]
        res = simulate_step(s_snr.val, s_fd.val * 1e-3, s_sir.val, s_beta.val, use_notch, selector)

        ax_const.clear()
        pts = res["rx_sym"][:600]
        ax_const.scatter(pts.real, pts.imag, s=10, alpha=0.55, color="tab:blue")
        ax_const.set_xlim(-2.0, 2.0); ax_const.set_ylim(-2.0, 2.0)
        ax_const.grid(True, alpha=0.35)
        ax_const.set_title(f"Takımyıldız ({res['mcs'].name})")
        ax_const.set_xlabel("I"); ax_const.set_ylabel("Q")

        ax_psd.clear()
        ax_psd.plot(res["f_raw"], 10 * np.log10(res["p_raw"] + 1e-12), color="tab:orange", alpha=0.6, label="Ham")
        ax_psd.plot(res["f_flt"], 10 * np.log10(res["p_flt"] + 1e-12), color="tab:blue", label="Filtreli")
        ax_psd.set_xlim(-0.25, 0.25)
        ax_psd.grid(True, alpha=0.35)
        ax_psd.set_title("Spektrum Yoğunluğu (PSD)")
        ax_psd.set_xlabel("f / f_s"); ax_psd.set_ylabel("dB")
        ax_psd.legend(fontsize=8)

        ax_eye.clear()
        sps, d, w = res["sps"], res["d"], res["mf_wave"]
        t_eye = np.arange(-sps, sps + 1) / sps
        for k in range(25, 160):
            seg = w[d + k * sps - sps: d + k * sps + sps + 1]
            if len(seg) == len(t_eye):
                ax_eye.plot(t_eye, seg.real, color="tab:green", alpha=0.12)
        ax_eye.grid(True, alpha=0.35)
        ax_eye.set_title(f"Göz Diyagramı (RRC β={s_beta.val:.2f})")
        ax_eye.set_xlabel("t / T_s")

        ax_info.clear(); ax_info.axis("off")
        f = res["feat"]
        info_txt = (
            f"Seçilen MCS: {res['mcs'].name} ({res['mcs'].rate:.2f} b/s/Hz nominal)   |   "
            f"Çerçeve Goodput: {res['goodput_frame']:.2f} b/s/Hz   |   "
            f"Görsel Link BER: {res['ber_vis']:.4e}   |   "
            f"Pilot Öznitelikleri -> Kestirilen SNR: {f[0]:.1f} dB, Korelasyon: {f[1]:.3f}"
        )
        ax_info.text(0.5, 0.5, info_txt, ha="center", va="center", fontsize=10.5,
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="#eef5ff", edgecolor="#3b82f6"))
        fig.canvas.draw_idle()

    for sl in (s_snr, s_fd, s_sir, s_beta):
        sl.on_changed(redraw)
    chk.on_clicked(redraw)
    redraw()

    if args.preview:
        out_p = os.path.join(RES_DIR, "live_simulator_preview.png")
        fig.savefig(out_p, dpi=130)
        plt.close(fig)
        print("Önizleme kaydedildi:", out_p)
    else:
        plt.show()


if __name__ == "__main__":
    main()
