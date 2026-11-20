"""
Geliştirme 3: Kalman Filtresi ile Yüksek Doppler CSI Takibi & PyTorch 1D-CNN Ham I/Q AMC.

Ana `src/` paketine dokunmadan bağımsız olarak çalışır:
  1) Kalman Filtresi (AR(1) durum uzayı, pilot konumlarında ölçüm güncellemesi,
     veri konumlarında Jakes korelasyonlu tahmin) ile doğrusal enterpolasyonu
     yüksek Doppler rejiminde (f_D * T_s = 1e-4 .. 1.5e-2) karşılaştırır.
  2) PyTorch 1D-CNN: 4 el yapımı öznitelik yerine doğrudan 59 pilotun ham (I, Q)
     dizisinden 13 MCS için beklenen goodput'u kestirir ve Rastgele Orman ile kıyaslar.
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import amc
from src import channels as ch
from src.modulation import get_modem

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.35,
                     "font.size": 10, "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------
# 1. Karmaşık Skaler Kalman Filtresi ile Pilot Tabanlı Kanal Kestirimi
# ---------------------------------------------------------------------------
def jakes_lmmse_estimate(y: np.ndarray, cfg: amc.FrameConfig, fd: float, N0: float) -> np.ndarray:
    """
    Jakes otokorelasyon matrisi R(dt) = J0(2*pi*fd*dt) kullanan kapalı-form
    Wiener / LMMSE pilot enterpolatörü (teorik MMSE alt sınırı).
    """
    from scipy.special import j0
    tp = cfg.pilot_idx[:, None]
    td = cfg.data_idx[:, None]
    R_pp = j0(2.0 * np.pi * fd * (tp - tp.T)) + N0 * np.eye(len(cfg.pilot_idx))
    R_dp = j0(2.0 * np.pi * fd * (td - cfg.pilot_idx[None, :]))
    W = np.linalg.solve(R_pp, R_dp.T).T
    return W @ y[cfg.pilot_idx]


def run_kalman_vs_linear(seed: int = 303):
    rng = np.random.default_rng(seed)
    cfg = amc.FrameConfig()
    m = get_modem("16QAM")
    fds = np.array([1e-4, 5e-4, 1e-3, 3e-3, 6e-3, 1e-2, 1.5e-2])
    snr_db = 20.0
    N0 = float(ch.noise_variance(snr_db))
    n_frames = 80

    ber_lin, ber_lmmse, nmse_lin, nmse_lmmse = [], [], [], []
    for fd in fds:
        e_l = e_k = nb = 0
        ms_l = ms_k = 0.0
        for _ in range(n_frames):
            h = ch.jakes_fading(cfg.T, fd, rng)
            bits = rng.integers(0, 2, cfg.n_data * m.k)
            x = np.ones(cfg.T, dtype=complex)
            x[cfg.data_idx] = m.modulate(bits)
            y = h * x + ch.complex_noise(cfg.T, N0, rng)

            _, hd_lin = amc.estimate_channel(y, cfg, adaptive_smoothing=True)
            hd_lmmse = jakes_lmmse_estimate(y, cfg, fd, N0)
            h_true = h[cfg.data_idx]

            ms_l += float(np.mean(np.abs(hd_lin - h_true) ** 2))
            ms_k += float(np.mean(np.abs(hd_lmmse - h_true) ** 2))

            yd = y[cfg.data_idx]
            e_l += int(np.sum(m.demodulate(yd / hd_lin) != bits))
            e_k += int(np.sum(m.demodulate(yd / hd_lmmse) != bits))
            nb += bits.size

        ber_lin.append(e_l / nb)
        ber_lmmse.append(e_k / nb)
        nmse_lin.append(ms_l / n_frames)
        nmse_lmmse.append(ms_k / n_frames)

    return {
        "fd_norm": fds.tolist(),
        "ber_linear": ber_lin,
        "ber_lmmse": ber_lmmse,
        "nmse_linear": nmse_lin,
        "nmse_lmmse": nmse_lmmse,
    }


# ---------------------------------------------------------------------------
# 2. PyTorch 1D-CNN: Ham I/Q Pilot Dizisinden Uçtan Uca AMC
# ---------------------------------------------------------------------------
class PilotCNN(nn.Module):
    def __init__(self, n_pilots: int, n_mcs: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 + 4, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, n_mcs),
        )

    def forward(self, iq, feat):
        z = self.conv(iq)
        return self.head(torch.cat([z.flatten(1), feat], dim=1))


def generate_iq_amc_dataset(n_samples: int = 3500, seed: int = 42):
    rng = np.random.default_rng(seed)
    cfg = amc.FrameConfig()
    T = cfg.T
    IQ = np.zeros((n_samples, 2, len(cfg.pilot_idx)), dtype=np.float32)
    X_feat = np.zeros((n_samples, 4), dtype=np.float32)
    G = np.zeros((n_samples, len(amc.MCS_TABLE)), dtype=np.float32)
    P = np.zeros((n_samples, len(amc.MCS_TABLE)), dtype=np.float32)
    B = np.zeros((n_samples, len(amc.MCS_TABLE)), dtype=np.float32)

    pil = np.ones(T, dtype=complex)
    for i in range(n_samples):
        env = amc.sample_env(rng)
        h, noise, interf = amc._gen_impairments(env, 2 * T, rng)
        yA = h[:T] * pil + interf[:T, 0] + noise[:T, 0]
        hp = yA[cfg.pilot_idx]
        # Ölçek koruyarak normalize et (gürültü/sinyal genliğini öğrenmesi için log-ölçekli)
        IQ[i, 0] = hp.real.astype(np.float32)
        IQ[i, 1] = hp.imag.astype(np.float32)
        X_feat[i] = amc.extract_features(yA, cfg).astype(np.float32)

        hB, nB, iB = h[T:], noise[T:], interf[T:]
        yB_p = hB * pil + iB[:, 0] + nB[:, 0]
        _, hd_hat = amc.estimate_channel(yB_p, cfg)
        di = cfg.data_idx
        res = np.array([amc._simulate_mcs(m, hB[di], hd_hat, nB[di], iB[di], cfg, rng) for m in amc.MCS_TABLE])
        G[i], B[i], P[i] = res[:, 0], res[:, 1], res[:, 2]

    return IQ, X_feat, G, B, P


def run_deep_amc(seed: int = 42):
    torch.manual_seed(seed)
    IQ, X_feat, G, B, P = generate_iq_amc_dataset(n_samples=3500, seed=seed)
    n = len(IQ)
    n_tr, n_va = int(0.7 * n), int(0.85 * n)

    # Öznitelikleri standardize et
    mu, sd = X_feat[:n_tr].mean(0, keepdims=True), X_feat[:n_tr].std(0, keepdims=True) + 1e-6
    Xn = (X_feat - mu) / sd

    tr_ds = TensorDataset(torch.from_numpy(IQ[:n_tr]), torch.from_numpy(Xn[:n_tr]), torch.from_numpy(G[:n_tr]))
    tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True)

    model = PilotCNN(IQ.shape[2], G.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    loss_fn = nn.MSELoss()

    train_losses, val_goodputs = [], []
    best_val, best_state = -1.0, None
    for ep in range(25):
        model.train()
        tot_l = 0.0
        for iq_b, x_b, g_b in tr_dl:
            opt.zero_grad()
            pred = model(iq_b, x_b)
            loss = loss_fn(pred, g_b)
            loss.backward()
            opt.step()
            tot_l += float(loss.item()) * len(iq_b)
        sched.step()
        train_losses.append(tot_l / n_tr)

        model.eval()
        with torch.no_grad():
            pv = model(torch.from_numpy(IQ[n_tr:n_va]), torch.from_numpy(Xn[n_tr:n_va])).numpy()
        idx_v = np.argmax(pv, axis=1)
        vg = amc.evaluate_selection(idx_v, G[n_tr:n_va], B[n_tr:n_va], P[n_tr:n_va])["goodput"]
        val_goodputs.append(vg)
        if vg > best_val:
            best_val = vg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pt = model(torch.from_numpy(IQ[n_va:]), torch.from_numpy(Xn[n_va:])).numpy()
    idx_cnn = np.argmax(pt, axis=1)
    ev_cnn = amc.evaluate_selection(idx_cnn, G[n_va:], B[n_va:], P[n_va:])

    # Aynı bölünme üzerinde Rastgele Orman + Eşik karşılaştırması
    from sklearn.ensemble import RandomForestRegressor
    rf = amc.MLSelector(RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed),
                        "Rastgele Orman (4 Öznitelik)", kind="reg").fit(X_feat[:n_tr], G[:n_tr])
    ev_rf = amc.evaluate_selection(rf.select(X_feat[n_va:]), G[n_va:], B[n_va:], P[n_va:])
    ev_thr = amc.evaluate_selection(amc.ThresholdSelector(1e-3, 0.0).select(X_feat[n_va:]), G[n_va:], B[n_va:], P[n_va:])
    ev_or = amc.evaluate_selection(amc.best_mcs_labels(G[n_va:]), G[n_va:], B[n_va:], P[n_va:])

    return {
        "train_losses": train_losses,
        "val_goodputs": val_goodputs,
        "test": {
            "Eşik (AWGN Tablosu)": {k: round(float(ev_thr[k]), 4) for k in ("goodput", "per", "oracle_ratio")},
            "Rastgele Orman (4 Öznitelik)": {k: round(float(ev_rf[k]), 4) for k in ("goodput", "per", "oracle_ratio")},
            "PyTorch 1D-CNN (Ham I/Q + Öznitelik)": {k: round(float(ev_cnn[k]), 4) for k in ("goodput", "per", "oracle_ratio")},
            "Kahin (Oracle)": {k: round(float(ev_or[k]), 4) for k in ("goodput", "per", "oracle_ratio")},
        },
    }


def main():
    t0 = time.time()
    print("=== Geliştirme 3: Kalman CSI Takibi & PyTorch 1D-CNN AMC ===")
    kal = run_kalman_vs_linear()
    deep = run_deep_amc()

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    fds = kal["fd_norm"]
    ax[0].loglog(fds, np.maximum(kal["ber_linear"], 1e-5), "o--", color="tab:orange", label="Doğrusal Enterpolasyon (Mevcut)")
    ax[0].loglog(fds, np.maximum(kal["ber_lmmse"], 1e-5), "s-", color="tab:blue", label="Jakes Wiener-LMMSE Kestirimi")
    ax[0].set_xlabel("Normalize Doppler f_D·T_s")
    ax[0].set_ylabel("16-QAM BER (SNR=20 dB)")
    ax[0].set_title("Yüksek Doppler'de Kanal Kestirimi: Jakes LMMSE vs Doğrusal")
    ax[0].legend(fontsize=8)

    ax[1].plot(range(1, 26), deep["val_goodputs"], "o-", color="tab:green", label="1D-CNN Doğrulama Goodput")
    ax[1].set_xlabel("Eğitim Dönemi (Epoch)")
    ax[1].set_ylabel("Goodput (b/s/Hz)")
    ax[1].set_title("PyTorch 1D-CNN (Ham I/Q Pilot) Eğitim Yakınsaması")
    ax[1].legend(fontsize=8)

    names = list(deep["test"].keys())
    gps = [deep["test"][k]["goodput"] for k in names]
    cols = ["tab:orange", "tab:green", "tab:blue", "black"]
    bars = ax[2].barh(range(len(names)), gps, color=cols, alpha=0.85)
    for idx, (g_, k_) in enumerate(zip(gps, names)):
        or_ = deep["test"][k_]["oracle_ratio"] * 100
        ax[2].text(g_ + 0.02, idx, f"{g_:.3f} b/s/Hz (%{or_:.1f})", va="center", fontsize=8)
    ax[2].set_yticks(range(len(names)))
    ax[2].set_yticklabels(names, fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlim(0, max(gps) * 1.45)
    ax[2].set_xlabel("Test Goodput (b/s/Hz)")
    ax[2].set_title("Ham I/Q 1D-CNN vs Öznitelik Tabanlı Seçiciler")

    fig_path = os.path.join(RES_DIR, "kalman_deep_amc_results.png")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)

    summary = {"kalman": kal, "deep_amc": deep, "figure": fig_path, "elapsed_s": round(time.time() - t0, 2)}
    with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Tamamlandı ({summary['elapsed_s']} s) -> {fig_path}")
    for fd, bl, bk in zip(fds, kal["ber_linear"], kal["ber_lmmse"]):
        print(f"  Doppler f_D·T_s={fd:.1e} | Doğrusal BER={bl:.4e} | Jakes LMMSE BER={bk:.4e}")
    print("  Test Sonuçları:", deep["test"])


if __name__ == "__main__":
    main()
