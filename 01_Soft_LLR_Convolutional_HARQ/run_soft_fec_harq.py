"""
Geliştirme 1: Yumuşak Kararlı (Soft-LLR) Demodülasyon + Konvolüsyonel Viterbi FEC + Chase-HARQ.

Ana `src/` paketine dokunmadan bağımsız olarak çalışır:
  1) Tüm doğrusal modülasyonlar (BPSK, QPSK, 8PSK, 16QAM, 64QAM, 256QAM) için Max-Log-MAP LLR hesaplar.
  2) K=5 ([23, 35] oktal, oran R=1/2, d_free=7) konvolüsyonel kodlayıcı ve vektörize yumuşak-karar Viterbi kod çözücü uygular.
  3) Chase Combining HARQ (maksimum 3 iletim, LLR toplama) ile paket hata oranı (PER) ve etkin goodput'u analiz eder.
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
from src import coding as hc
from src import theory as th
from src.modulation import get_modem

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.35,
                     "font.size": 10, "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------
# 1. Max-Log-MAP Soft LLR Demapper (LLR > 0 -> bit 0, LLR < 0 -> bit 1)
# ---------------------------------------------------------------------------
def compute_llr(r: np.ndarray, modem, N0: float, h: np.ndarray | float = 1.0) -> np.ndarray:
    """
    Max-Log-MAP LLR:
        L(b_j) = (1 / N0_eff) * ( min_{s: b_j=1} |y - s|^2 - min_{s: b_j=0} |y - s|^2 )
    Burada y = r / h (eş-evreli ZF sonrası) ve N0_eff = N0 / |h|^2.
    """
    r = np.asarray(r, dtype=complex)
    h_arr = np.asarray(h, dtype=complex)
    y = r / h_arr
    n0_eff = np.maximum(N0 / (np.abs(h_arr) ** 2 + 1e-12), 1e-9)

    C = modem.constellation
    bt = modem.bit_table  # (M, k)
    k = modem.k
    # (N, M) uzaklık karesi
    d2 = np.abs(y[:, None] - C[None, :]) ** 2
    llrs = np.empty((len(y), k), dtype=float)
    for j in range(k):
        m0 = bt[:, j] == 0
        m1 = ~m0
        d0 = np.min(d2[:, m0], axis=1)
        d1 = np.min(d2[:, m1], axis=1)
        llrs[:, j] = (d1 - d0) / n0_eff
    return llrs.reshape(-1)


# ---------------------------------------------------------------------------
# 2. K=5, R=1/2 Konvolüsyonel Kodlayıcı & Yumuşak Karar Viterbi
# ---------------------------------------------------------------------------
class ConvCodeK5:
    """K=5 (16 durum), g1=0o23 (10011), g2=0o35 (11101), oran R=1/2."""

    def __init__(self):
        self.K = 5
        self.n_states = 1 << (self.K - 1)  # 16
        self.g1 = 0b10011
        self.g2 = 0b11101
        self.next_state = np.zeros((self.n_states, 2), dtype=np.int32)
        self.out_bits = np.zeros((self.n_states, 2, 2), dtype=np.int8)
        for s in range(self.n_states):
            for u in (0, 1):
                reg = (u << (self.K - 1)) | s
                b1 = bin(reg & self.g1).count("1") & 1
                b2 = bin(reg & self.g2).count("1") & 1
                self.next_state[s, u] = reg >> 1
                self.out_bits[s, u, 0] = b1
                self.out_bits[s, u, 1] = b2
        # BPSK eşlenikleri: 0 -> +1, 1 -> -1 (LLR > 0 => bit 0 ile uyumlu)
        self.out_bpsk = 1.0 - 2.0 * self.out_bits  # (16, 2, 2)

        # Geriye dönük geçiş tablosu (vektörize Viterbi adımı için)
        self.prev_states = np.zeros((self.n_states, 2), dtype=np.int32)
        self.prev_inputs = np.zeros((self.n_states, 2), dtype=np.int32)
        self.prev_bpsk = np.zeros((self.n_states, 2, 2), dtype=float)
        cnt = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            for u in (0, 1):
                ns = self.next_state[s, u]
                idx = cnt[ns]
                self.prev_states[ns, idx] = s
                self.prev_inputs[ns, idx] = u
                self.prev_bpsk[ns, idx] = self.out_bpsk[s, u]
                cnt[ns] += 1

    def encode(self, bits: np.ndarray, terminate: bool = True) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.int8).reshape(-1)
        if terminate:
            bits = np.concatenate([bits, np.zeros(self.K - 1, dtype=np.int8)])
        state = 0
        out = np.empty((len(bits), 2), dtype=np.int8)
        for i, u in enumerate(bits):
            out[i] = self.out_bits[state, u]
            state = int(self.next_state[state, u])
        return out.reshape(-1)

    def decode_soft(self, llrs: np.ndarray, terminated: bool = True) -> np.ndarray:
        """Yumuşak karar Viterbi: korelasyon metriğini maksimize eder."""
        y = np.asarray(llrs, dtype=float).reshape(-1, 2)
        T = len(y)
        pm = np.full(self.n_states, -1e18)
        pm[0] = 0.0
        tb_state = np.zeros((T, self.n_states), dtype=np.int32)
        tb_input = np.zeros((T, self.n_states), dtype=np.int8)

        # (16, 2, 2) * (T, 2) -> tüm T adımları için dal metriklerini önceden hesapla
        bm_all = np.einsum("nsj,tj->tns", self.prev_bpsk, y)  # (T, 16, 2)
        ps = self.prev_states  # (16, 2)
        pi = self.prev_inputs  # (16, 2)

        for t in range(T):
            cand = pm[ps] + bm_all[t]  # (16, 2)
            best = np.argmax(cand, axis=1)
            pm = cand[np.arange(self.n_states), best]
            tb_state[t] = ps[np.arange(self.n_states), best]
            tb_input[t] = pi[np.arange(self.n_states), best]

        state = 0 if terminated else int(np.argmax(pm))
        dec = np.empty(T, dtype=np.int8)
        for t in range(T - 1, -1, -1):
            dec[t] = tb_input[t, state]
            state = int(tb_state[t, state])
        return dec[: T - (self.K - 1)] if terminated else dec

    def decode_hard(self, bits: np.ndarray, terminated: bool = True) -> np.ndarray:
        llrs = np.where(np.asarray(bits) == 0, 1.0, -1.0)
        return self.decode_soft(llrs, terminated=terminated)


# ---------------------------------------------------------------------------
# Deney A: AWGN Kanalında Kodsuz vs Hamming(7,4) vs Sert/Yumuşak Viterbi
# ---------------------------------------------------------------------------
def run_fec_awgn(seed: int = 101):
    rng = np.random.default_rng(seed)
    conv = ConvCodeK5()
    snrs = np.arange(-2, 19, 1)
    n_pkts = 120
    pkt_bits = 140  # 7'nin katı

    results = {}
    for mod_name in ("QPSK", "16QAM"):
        m = get_modem(mod_name)
        res = {k: [] for k in ("uncoded", "hamming74", "viterbi_hard", "viterbi_soft")}
        for snr in snrs:
            N0 = float(ch.noise_variance(snr))
            err = dict.fromkeys(res, 0)
            tot = 0
            for _ in range(n_pkts):
                info = rng.integers(0, 2, pkt_bits, dtype=np.int8)
                tot += pkt_bits

                # 1) Kodsuz
                s_u = m.modulate(info)
                r_u = s_u + ch.complex_noise(len(s_u), N0, rng)
                err["uncoded"] += int(np.sum(m.demodulate(r_u) != info))

                # 2) Hamming(7,4) sert karar
                c_h = hc.interleave(hc.hamming74_encode(info))
                pad_h = (-len(c_h)) % m.k
                s_h = m.modulate(np.concatenate([c_h, np.zeros(pad_h, dtype=np.int8)]))
                r_h = s_h + ch.complex_noise(len(s_h), N0, rng)
                rx_h = m.demodulate(r_h)[: len(c_h)]
                err["hamming74"] += int(np.sum(hc.hamming74_decode(hc.deinterleave(rx_h)) != info))

                # 3) Konvolüsyonel K=5 (Sert ve Yumuşak Viterbi)
                c_v = conv.encode(info, terminate=True)
                pad_v = (-len(c_v)) % m.k
                s_v = m.modulate(np.concatenate([c_v, np.zeros(pad_v, dtype=np.int8)]))
                r_v = s_v + ch.complex_noise(len(s_v), N0, rng)
                rx_v = m.demodulate(r_v)[: len(c_v)]
                llrs = compute_llr(r_v, m, N0)[: len(c_v)]
                err["viterbi_hard"] += int(np.sum(conv.decode_hard(rx_v) != info))
                err["viterbi_soft"] += int(np.sum(conv.decode_soft(llrs) != info))

            for k in res:
                res[k].append(err[k] / tot)
        results[mod_name] = {k: list(map(float, v)) for k, v in res.items()}
    return snrs, results


# ---------------------------------------------------------------------------
# Deney B: Rayleigh Sönümleme + Chase Combining HARQ (Maks. 3 İletim)
# ---------------------------------------------------------------------------
def run_harq_rayleigh(seed: int = 202):
    rng = np.random.default_rng(seed)
    conv = ConvCodeK5()
    m = get_modem("16QAM")
    snrs = np.arange(0, 25, 2)
    n_pkts = 250
    pkt_bits = 140
    max_tx = 3

    out = {
        "snr_db": snrs.tolist(),
        "per_no_harq": [],
        "per_harq_chase": [],
        "eff_rate_no_harq": [],
        "eff_rate_harq_chase": [],
        "avg_tx": [],
    }
    nominal_rate = m.k * (pkt_bits / len(conv.encode(np.zeros(pkt_bits, dtype=np.int8))))

    for snr in snrs:
        N0 = float(ch.noise_variance(snr))
        fail_1tx = 0
        fail_harq = 0
        total_tx = 0

        for _ in range(n_pkts):
            info = rng.integers(0, 2, pkt_bits, dtype=np.int8)
            c = conv.encode(info, terminate=True)
            perm = rng.permutation(len(c))
            c_int = c[perm]
            pad = (-len(c_int)) % m.k
            tx_bits = np.concatenate([c_int, np.zeros(pad, dtype=np.int8)])
            s = m.modulate(tx_bits)

            llr_comb = np.zeros(len(c), dtype=float)
            success = False
            for tx_idx in range(1, max_tx + 1):
                total_tx += 1
                # Yarı-statik blok Rayleigh kanal (her HARQ yeniden iletimi bağımsız sönümleme görür -> zaman çeşitlemesi)
                h = ch.block_rayleigh(len(s), max(1, len(s) // 2), rng)
                r = h * s + ch.complex_noise(len(s), N0, rng)
                llrs_tx = compute_llr(r, m, N0, h)[: len(c)]
                deint = np.empty_like(llrs_tx)
                deint[perm] = llrs_tx
                llr_comb += deint

                dec = conv.decode_soft(llr_comb)
                ok = bool(np.all(dec == info))
                if tx_idx == 1 and not ok:
                    fail_1tx += 1
                if ok:
                    success = True
                    break
            if not success:
                fail_harq += 1

        per_1 = fail_1tx / n_pkts
        per_h = fail_harq / n_pkts
        avg_t = total_tx / n_pkts
        out["per_no_harq"].append(per_1)
        out["per_harq_chase"].append(per_h)
        out["eff_rate_no_harq"].append(nominal_rate * (1.0 - per_1))
        out["eff_rate_harq_chase"].append((nominal_rate / avg_t) * (1.0 - per_h))
        out["avg_tx"].append(avg_t)

    return out


def main():
    t0 = time.time()
    print("=== Geliştirme 1: Soft-LLR + Konvolüsyonel Viterbi + Chase-HARQ ===")
    snrs_a, fec_res = run_fec_awgn()
    harq_res = run_harq_rayleigh()

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    styles = [
        ("uncoded", "k:", "Kodsuz"),
        ("hamming74", "tab:orange", "Hamming(7,4) Sert"),
        ("viterbi_hard", "tab:green", "Konv. K=5 Sert Viterbi"),
        ("viterbi_soft", "tab:blue", "Konv. K=5 Yumuşak Viterbi (LLR)"),
    ]
    for i, mod_name in enumerate(("QPSK", "16QAM")):
        for key, st, lab in styles:
            vals = np.maximum(fec_res[mod_name][key], 1e-5)
            if st.startswith("k"):
                ax[i].semilogy(snrs_a, vals, st, lw=1.8, label=lab)
            else:
                ax[i].semilogy(snrs_a, vals, "o-", color=st, ms=4, label=lab)
        ax[i].axhline(1e-3, color="gray", ls="--", lw=0.8)
        ax[i].set_ylim(1e-5, 0.5)
        ax[i].set_xlabel("Es/N0 (dB)")
        ax[i].set_ylabel("BER")
        ax[i].set_title(f"{mod_name} AWGN: Kodlama Kazancı Karşılaştırması")
        ax[i].legend(fontsize=8)

    snrs_h = harq_res["snr_db"]
    ax[2].semilogy(snrs_h, np.maximum(harq_res["per_no_harq"], 1e-4), "s--", color="tab:red", label="PER (HARQ Yok)")
    ax[2].semilogy(snrs_h, np.maximum(harq_res["per_harq_chase"], 1e-4), "o-", color="tab:blue", label="PER (Chase-HARQ, Maks 3)")
    ax[2].set_xlabel("Ortalama Es/N0 (dB)")
    ax[2].set_ylabel("Paket Hata Oranı (PER)")
    ax[2].set_title("16QAM Rayleigh: Chase-HARQ ile PER ve Verim")
    ax2 = ax[2].twinx()
    ax2.plot(snrs_h, harq_res["eff_rate_no_harq"], "^:", color="tab:orange", label="Goodput (HARQ Yok)")
    ax2.plot(snrs_h, harq_res["eff_rate_harq_chase"], "d-", color="tab:green", label="Goodput (Chase-HARQ)")
    ax2.set_ylabel("Etkin Goodput (b/s/Hz)")
    ax2.grid(False)
    lines1, labels1 = ax[2].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax[2].legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")

    fig_path = os.path.join(RES_DIR, "soft_fec_harq_results.png")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    summary = {
        "awgn_fec": {"snr_db": snrs_a.tolist(), "curves": fec_res},
        "rayleigh_harq": harq_res,
        "figure": fig_path,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı ({summary['elapsed_s']} s) -> {fig_path}")
    for snr_idx, s in enumerate(snrs_h):
        print(f"  Rayleigh 16QAM SNR={s:2d} dB | PER: {harq_res['per_no_harq'][snr_idx]*100:5.1f}% -> "
              f"{harq_res['per_harq_chase'][snr_idx]*100:5.1f}% | "
              f"Goodput: {harq_res['eff_rate_no_harq'][snr_idx]:.2f} -> {harq_res['eff_rate_harq_chase'][snr_idx]:.2f} b/s/Hz")


if __name__ == "__main__":
    main()
