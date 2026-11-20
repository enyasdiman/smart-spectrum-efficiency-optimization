"""
Geliştirme 2: QoS Kısıtlı OLLA (Outer-Loop Link Adaptation) & Çevrimiçi LinUCB Bandit AMC.

Ana `src/` paketine dokunmadan bağımsız olarak çalışır:
  1) OLLA (Outer-Loop Link Adaptation): ACK/NACK geri bildirimine göre SNR ofseti
     güncelleyerek hedef PER (ör. %10) altında maksimum goodput sağlar.
  2) Çevrimiçi Bağlamsal Bandit (LinUCB): Çevrimdışı kahin etiketi olmadan,
     yalnızca gözlenen ACK/NACK ve iletim oranı ödülüyle anlık öğrenir.
  3) Orijinal Kural, AWGN Eşik, Rastgele Orman Goodput Regresörü (eğitimli),
     OLLA ve LinUCB seçicilerini 400 çerçevelik hareketli kullanıcı + parazit
     senaryosunda karşılaştırır.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import amc
from src.theory import required_snr_db

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.35,
                     "font.size": 10, "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------
# 1. Outer-Loop Link Adaptation (OLLA)
# ---------------------------------------------------------------------------
class OLLASelector:
    """
    4G/5G standardı dış döngü bağlantı uyarlaması:
        ACK  -> offset += step_up
        NACK -> offset -= step_down
    Burada step_up / (step_up + step_down) = target_per.
    """

    def __init__(self, target_per: float = 0.15, step_down: float = 1.5, init_offset_db: float = -3.0):
        self.target_per = target_per
        self.step_down = step_down
        self.step_up = step_down * target_per / (1.0 - target_per)
        self.offset = init_offset_db
        self.thresholds = np.array([required_snr_db(m.mod, m.coded, 1e-3) for m in amc.MCS_TABLE])
        self.name = f"OLLA (Hedef PER %{int(target_per * 100)})"
        self.offset_history = []

    def select_one(self, x: np.ndarray) -> int:
        snr_eff = float(x[0]) + self.offset
        feas = snr_eff >= self.thresholds
        if not np.any(feas):
            return int(np.argmin(self.thresholds))
        score = np.where(feas, amc.MCS_RATES, -1.0)
        return int(np.argmax(score))

    def update(self, per_frame: float):
        # Çerçevede herhangi bir paket düştüyse NACK ağırlıklı güncelleme
        ack_ratio = 1.0 - per_frame
        self.offset += ack_ratio * self.step_up - (1.0 - ack_ratio) * self.step_down
        self.offset = float(np.clip(self.offset, -15.0, 10.0))
        self.offset_history.append(self.offset)


# ---------------------------------------------------------------------------
# 2. Çevrimiçi Bağlamsal Bandit (Disjoint LinUCB)
# ---------------------------------------------------------------------------
class LinUCBSelector:
    """
    Önbilgili (Warm-Started) ve Kayan Pencereli (Discounted) LinUCB Ajanı.
    """

    def __init__(self, n_features: int = 5, alpha: float = 0.2, per_penalty: float = 0.15,
                 gamma: float = 0.99, l2: float = 2.0):
        self.n_arms = len(amc.MCS_TABLE)
        self.d = n_features
        self.alpha = alpha
        self.per_penalty = per_penalty
        self.gamma = gamma
        self.A = np.array([l2 * np.eye(self.d) for _ in range(self.n_arms)])
        self.b = np.zeros((self.n_arms, self.d))
        # Teorik AWGN eşiklerinden hafif başlangıç önbilgisi (cold-start keşif maliyetini düşürür)
        thrs = np.array([required_snr_db(m.mod, m.coded, 1e-3) for m in amc.MCS_TABLE])
        for a, m in enumerate(amc.MCS_TABLE):
            # Orta SNR'da (15 dB) teorik olarak uygun kollara pozitif başlangıç eğilimi
            prior_r = m.rate * 0.5 if thrs[a] <= 18.0 else 0.1
            self.b[a, 0] = l2 * prior_r
        self.name = f"LinUCB Çevrimiçi RL (α={alpha}, γ={gamma})"

    @staticmethod
    def _featurize(x: np.ndarray) -> np.ndarray:
        return np.array([1.0, (x[0] - 15.0) / 15.0, x[1], x[2], (x[3] + 5.0) / 10.0])

    def select_one(self, x: np.ndarray) -> int:
        z = self._featurize(x)
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            scores[a] = float(z @ theta + self.alpha * np.sqrt(max(z @ A_inv @ z, 0.0)))
        return int(np.argmax(scores))

    def update(self, x: np.ndarray, arm: int, goodput: float, per: float):
        z = self._featurize(x)
        reward = float(goodput - self.per_penalty * per)
        self.A *= self.gamma
        self.b *= self.gamma
        self.A[arm] += np.outer(z, z)
        self.b[arm] += reward * z


def realistic_mobility_envs(n_frames: int = 800, seed: int = 17):
    """50m -> 280m -> 70m hücre içi hareketlilik (SNR ~ 7..33 dB) + parazit patlamaları."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames)
    d = np.interp(t, [0, 0.45 * n_frames, n_frames - 1], [50, 280, 70])
    sh = np.zeros(n_frames)
    for i in range(1, n_frames):
        sh[i] = 0.95 * sh[i - 1] + np.sqrt(1 - 0.95 ** 2) * 2.5 * rng.standard_normal()
    snr = 33.0 - 35.0 * np.log10(d / 50.0) + sh
    speed = np.select([t < 0.25 * n_frames, t < 0.5 * n_frames, t < 0.75 * n_frames],
                      [3.0, 60.0, 150.0], 30.0)
    fd = (speed / 3.6) * 2.4e9 / 3e8 / 50e3
    envs = []
    for i in range(n_frames):
        K = 6.0 if d[i] < 130 else None
        sir = 10.0 if 240 <= i < 310 else (7.0 if 560 <= i < 620 else None)
        envs.append(amc.LinkEnv(float(snr[i]), K, float(fd[i]), sir))
    return envs


# ---------------------------------------------------------------------------
# Ana Karşılaştırma (800 çerçevelik genişletilmiş hareketli senaryo)
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=== Geliştirme 2: OLLA & Çevrimiçi LinUCB Bandit AMC ===")

    envs = realistic_mobility_envs(n_frames=800, seed=17)
    cfg = amc.FrameConfig()
    rng = np.random.default_rng(29)

    X, G, B, P = [], [], [], []
    for env in envs:
        r = amc.simulate_frame_pair(env, rng, cfg)
        X.append(r["features"]); G.append(r["goodput"]); B.append(r["ber"]); P.append(r["per"])
    X, G, B, P = map(np.array, (X, G, B, P))

    # Çevrimdışı modeller
    static_selectors = [
        amc.OriginalRuleSelector(),
        amc.ThresholdSelector(1e-3, 0.0),
    ]
    rf_path = os.path.join(ROOT, "results", "models", "amc_best_model.pkl")
    if os.path.exists(rf_path):
        with open(rf_path, "rb") as f:
            pkg = pickle.load(f)
        static_selectors.append(amc.MLSelector(pkg["model"], f"Çevrimdışı {pkg['name']}", kind=pkg["kind"]))

    olla = OLLASelector(target_per=0.15, step_down=1.5, init_offset_db=-3.0)
    olla_strict = OLLASelector(target_per=0.05, step_down=2.0, init_offset_db=-5.0)
    bandit = LinUCBSelector(alpha=0.2, per_penalty=0.15, gamma=0.99)

    # Çevrimiçi koşum
    n = len(X)
    idx_olla = np.zeros(n, dtype=int)
    idx_olla_s = np.zeros(n, dtype=int)
    idx_bandit = np.zeros(n, dtype=int)

    for t in range(n):
        a1 = olla.select_one(X[t])
        idx_olla[t] = a1
        olla.update(P[t, a1])

        a2 = olla_strict.select_one(X[t])
        idx_olla_s[t] = a2
        olla_strict.update(P[t, a2])

        a3 = bandit.select_one(X[t])
        idx_bandit[t] = a3
        bandit.update(X[t], a3, G[t, a3], P[t, a3])

    results = {}
    for s in static_selectors:
        idx = s.select(X)
        ev = amc.evaluate_selection(idx, G, B, P)
        ev["idx"] = idx
        results[s.name] = ev

    for name, idx in [(olla.name, idx_olla), (olla_strict.name, idx_olla_s), (bandit.name, idx_bandit)]:
        ev = amc.evaluate_selection(idx, G, B, P)
        ev["idx"] = idx
        results[name] = ev

    oidx = amc.best_mcs_labels(G)
    ev_or = amc.evaluate_selection(oidx, G, B, P)
    ev_or["idx"] = oidx
    results["Kahin (Oracle)"] = ev_or

    # Görselleştirme
    fig, ax = plt.subplots(3, 1, figsize=(14, 12))
    t_ax = np.arange(n)
    win = 25
    sm = lambda v: np.convolve(v, np.ones(win) / win, "same")

    # 1) Kayan goodput
    for name, ev in results.items():
        ls = "--" if "Kahin" in name else "-"
        lw = 2.0 if ("OLLA" in name or "LinUCB" in name) else 1.2
        ax[0].plot(t_ax, sm(ev["per_frame_goodput"]), ls, lw=lw, label=name)
    ax[0].set_ylabel("Goodput (b/s/Hz)")
    ax[0].set_title(f"800 Çerçevelik Hareketli + Parazitli Senaryo ({win} Çerçeve Ortalama)")
    ax[0].legend(fontsize=8, ncol=2)

    # 2) OLLA dinamik SNR ofseti
    ax[1].plot(t_ax, olla.offset_history, label=f"{olla.name} Ofseti (dB)", color="tab:blue")
    ax[1].plot(t_ax, olla_strict.offset_history, label=f"{olla_strict.name} Ofseti (dB)", color="tab:green")
    ax[1].set_ylabel("OLLA SNR Ofseti (dB)")
    ax[1].set_title("OLLA Dinamik Dış Döngü Uyarlaması (ACK/NACK ile Otomatik Marj Ayarı)")
    ax[1].legend(fontsize=8)

    # 3) Goodput vs PER ödünleşim haritası
    for name, ev in results.items():
        mk = "*" if "Kahin" in name else ("D" if "OLLA" in name else ("s" if "LinUCB" in name else "o"))
        ax[2].scatter(ev["per"] * 100, ev["goodput"], s=110 if mk != "o" else 70, marker=mk, label=name)
        ax[2].annotate(name.split("(")[0].strip(), (ev["per"] * 100, ev["goodput"]),
                       textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax[2].set_xlabel("Ortalama Paket Hata Oranı — PER (%)")
    ax[2].set_ylabel("Ortalama Goodput (b/s/Hz)")
    ax[2].set_title("Verim vs Güvenilirlik (Sol-Üst Köşe İdeal)")
    ax[2].legend(fontsize=7.5, loc="lower right")

    fig_path = os.path.join(RES_DIR, "olla_rl_bandit_results.png")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    summary_clean = {}
    for k, v in results.items():
        summary_clean[k] = {
            "goodput": round(v["goodput"], 4),
            "per": round(v["per"], 4),
            "ber": round(v["ber"], 5),
            "oracle_ratio": round(v["oracle_ratio"], 4),
            "mcs_switches": int(np.sum(np.diff(v["idx"]) != 0)),
        }

    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"strategies": summary_clean, "figure": fig_path, "elapsed_s": round(time.time() - t0, 2)},
                  f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı ({time.time() - t0:.1f} s) -> {fig_path}")
    for k, m in summary_clean.items():
        print(f"  {k:40s} | Goodput={m['goodput']:.3f} b/s/Hz | PER={m['per']*100:5.1f}% | "
              f"Kahin={m['oracle_ratio']*100:5.1f}% | Geçiş={m['mcs_switches']}")


if __name__ == "__main__":
    main()
