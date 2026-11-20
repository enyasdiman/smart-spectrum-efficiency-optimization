"""
Akıllı Uyarlamalı Modülasyon ve Kodlama (AMC / DMC) çekirdeği.

Bağlantı-seviyesi çerçeve simülatörü:
    [16 önsöz pilotu][P][20 veri][P][20 veri] ... [P]      (P = pilot sembolü)

Alıcı pilotlardan kanalı kestirir (doğrusal enterpolasyon), eş-evreli (coherent)
şemaları sıfır-zorlamalı (ZF) tek-musluklu ekolayzırla, BFSK'yı ise eş-evresiz
olarak çözer. Her çerçevede tüm MCS'ler AYNI kanal/gürültü gerçekleşmesi altında
denenir (adil karşılaştırma) ve paket bazlı "goodput" (doğru alınan bilgi biti /
kanal kullanımı = b/s/Hz) ölçülür.

Geri besleme gecikmesini modellemek için kanal iki ardışık çerçeve (A, B) boyunca
sürekli üretilir: karar, A çerçevesinin pilotlarından çıkarılan özniteliklerle verilir,
sonuç B çerçevesinde ölçülür.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from .coding import hamming74_encode, hamming74_decode, CODE_RATE, _perm
from .modulation import get_modem
from .theory import required_snr_db

# ---------------------------------------------------------------------------
# MCS tablosu (spektral verimliliğe göre artan sırada)
# ---------------------------------------------------------------------------
_MCS_DEF = [
    ("BFSK", "BFSK", False),
    ("BPSK-H74", "BPSK", True),
    ("BPSK", "BPSK", False),
    ("QPSK-H74", "QPSK", True),
    ("8PSK-H74", "8PSK", True),
    ("QPSK", "QPSK", False),
    ("16QAM-H74", "16QAM", True),
    ("8PSK", "8PSK", False),
    ("64QAM-H74", "64QAM", True),
    ("16QAM", "16QAM", False),
    ("256QAM-H74", "256QAM", True),
    ("64QAM", "64QAM", False),
    ("256QAM", "256QAM", False),
]


@dataclass(frozen=True)
class MCS:
    name: str
    mod: str
    coded: bool

    @property
    def modem(self):
        return get_modem(self.mod)

    @property
    def rate(self) -> float:
        """Nominal spektral verimlilik [b/s/Hz] (pilot ek yükü hariç)."""
        m = self.modem
        return m.k * (CODE_RATE if self.coded else 1.0) / m.bw_factor


MCS_TABLE = [MCS(*d) for d in _MCS_DEF]
MCS_NAMES = [m.name for m in MCS_TABLE]
MCS_RATES = np.array([m.rate for m in MCS_TABLE])
FEATURE_NAMES = ["snr_est_db", "pilot_corr", "fading_cv", "fade_q10_db"]


@dataclass
class FrameConfig:
    n_packets: int = 6
    pkt_syms: int = 140          # 7'nin katı -> Hamming(7,4) blokları tam oturur
    pilot_spacing: int = 20
    preamble: int = 16

    def __post_init__(self):
        D = self.n_packets * self.pkt_syms
        assert D % self.pilot_spacing == 0
        pil = list(range(self.preamble))
        dat = []
        pos = self.preamble
        for _ in range(D // self.pilot_spacing):
            pil.append(pos)
            pos += 1
            dat.extend(range(pos, pos + self.pilot_spacing))
            pos += self.pilot_spacing
        pil.append(pos)
        pos += 1
        self.pilot_idx = np.array(pil)
        self.data_idx = np.array(dat)
        self.body_pilot_idx = self.pilot_idx[self.preamble:]
        self.T = pos

    @property
    def n_data(self):
        return self.n_packets * self.pkt_syms


@dataclass
class LinkEnv:
    """Bir çerçeve için kanal ortamı."""
    snr_db: float
    K_db: float | None = None        # None: Rayleigh, np.inf: AWGN, sayı: Rician K [dB]
    fd_norm: float = 1e-4            # f_D * T_s
    sir_db: float | None = None      # None: parazit yok

    def as_array(self):
        K = -99.0 if self.K_db is None else (99.0 if np.isinf(self.K_db) else self.K_db)
        S = 99.0 if self.sir_db is None else self.sir_db
        return np.array([self.snr_db, K, self.fd_norm, S])


# ---------------------------------------------------------------------------
# Alıcı tarafı: kanal kestirimi ve öznitelikler
# ---------------------------------------------------------------------------
def _smooth(x: np.ndarray, W: int) -> np.ndarray:
    if W <= 1:
        return x
    k = np.ones(W)
    return np.convolve(x, k, "same") / np.convolve(np.ones(len(x)), k, "same")


def estimate_channel(y: np.ndarray, cfg: FrameConfig, adaptive_smoothing: bool = True):
    """
    Pilotlardan (pilot = 1+0j) kanal kestirimi ve veri konumlarına doğrusal enterpolasyon.

    adaptive_smoothing=True ise pilot kestirimleri, gürültüden arındırılmış pilot
    korelasyonuna (kanalın ne kadar yavaş değiştiğine) göre seçilen pencereyle
    (1, 3 veya 5 pilot) yumuşatılır: yavaş kanalda gürültü ortalanır, hızlı kanalda
    takip bozulmaz.
    """
    hp = y[cfg.pilot_idx].copy()
    if adaptive_smoothing:
        pre = y[: cfg.preamble]
        N0 = np.mean(np.abs(np.diff(pre)) ** 2) / 2.0
        b = hp[cfg.preamble:]
        num = np.abs(np.mean(b[1:] * np.conj(b[:-1])))
        den = max(np.mean(np.abs(b) ** 2) - N0, 1e-9)
        rho = min(num / den, 1.0)
        W = 5 if rho > 0.98 else (3 if rho > 0.9 else 1)
        if W > 1:
            hp[: cfg.preamble] = np.mean(hp[: cfg.preamble])
            hp[cfg.preamble:] = _smooth(b, W)
    hd = np.interp(cfg.data_idx, cfg.pilot_idx, hp.real) + 1j * np.interp(cfg.data_idx, cfg.pilot_idx, hp.imag)
    return hp, hd


def extract_features(y: np.ndarray, cfg: FrameConfig) -> np.ndarray:
    """
    Alıcının gözlemleyebildiği (pilot tabanlı) bağlantı öznitelikleri:
        snr_est_db  : önsözden kestirilen SINR [dB]
        pilot_corr  : ardışık gövde pilotları arası normalize korelasyon (Doppler göstergesi)
        fading_cv   : |h|^2'nin değişim katsayısı (sönümleme şiddeti)
        fade_q10_db : |h|^2'nin %10'luk dilimi / ortalama [dB] (derin sönümleme göstergesi)
    """
    pre = y[: cfg.preamble]
    N0_hat = max(np.mean(np.abs(np.diff(pre)) ** 2) / 2.0, 1e-9)
    hp = y[cfg.body_pilot_idx]
    p = np.abs(hp) ** 2
    P_hat = max(np.mean(np.abs(y[cfg.pilot_idx]) ** 2) - N0_hat, 1e-4 * N0_hat)
    snr_est = 10 * np.log10(P_hat / N0_hat)
    corr = np.abs(np.sum(hp[1:] * np.conj(hp[:-1]))) / (np.sum(p[:-1]) + 1e-12)
    cv = np.std(p) / (np.mean(p) + 1e-12)
    q10 = 10 * np.log10(np.quantile(p, 0.1) / (np.mean(p) + 1e-12) + 1e-6)
    return np.array([snr_est, corr, cv, q10])


# ---------------------------------------------------------------------------
# Çerçeve simülasyonu
# ---------------------------------------------------------------------------
def _gen_impairments(env: LinkEnv, n: int, rng: np.random.Generator):
    h = ch.jakes_fading(n, env.fd_norm, rng, K_db=env.K_db)
    if env.K_db is not None and np.isinf(env.K_db):
        h = h * np.exp(1j * rng.uniform(-np.pi, np.pi))
    N0 = float(ch.noise_variance(env.snr_db))
    noise = ch.complex_noise((n, 2), N0, rng)          # 2. sütun yalnızca BFSK için
    if env.sir_db is None:
        interf = np.zeros((n, 2), dtype=complex)
    else:
        interf = np.stack([ch.cochannel_interference(n, env.sir_db, rng),
                           ch.cochannel_interference(n, env.sir_db, rng)], axis=1)
    return h, noise, interf


def _simulate_mcs(mcs: MCS, h_d, hd_hat, noise_d, interf_d, cfg: FrameConfig, rng):
    m = mcs.modem
    n_pk, ps = cfg.n_packets, cfg.pkt_syms
    n_coded = ps * m.k
    n_info = int(round(n_coded * CODE_RATE)) if mcs.coded else n_coded
    info = rng.integers(0, 2, (n_pk, n_info), dtype=np.int8)
    if mcs.coded:
        perm = _perm(n_coded)
        enc = hamming74_encode(info.reshape(-1)).reshape(n_pk, n_coded)
        tx = enc[:, perm]
    else:
        tx = info
    s = m.modulate(tx.reshape(-1))
    if m.dims == 2:      # eş-evresiz BFSK
        y = h_d[:, None] * s + interf_d + noise_d
        rx = m.demodulate(y)
    else:
        y = h_d * s + interf_d[:, 0] + noise_d[:, 0]
        rx = m.demodulate(y / hd_hat)
    rx = rx.reshape(n_pk, n_coded)
    if mcs.coded:
        de = np.empty_like(rx)
        de[:, perm] = rx
        dec = hamming74_decode(de.reshape(-1)).reshape(n_pk, n_info)
    else:
        dec = rx
    err = np.sum(dec != info, axis=1)
    ok = err == 0
    goodput = ok.sum() * n_info / (cfg.T * m.bw_factor)
    ber = err.sum() / info.size
    per = 1.0 - ok.mean()
    return goodput, ber, per


def simulate_frame_pair(env: LinkEnv, rng: np.random.Generator, cfg: FrameConfig | None = None):
    """
    A (geçmiş) ve B (mevcut) çerçevelerini sürekli kanal üzerinde simüle eder.
    Returns: dict(features=A özniteliği, features_now=B özniteliği,
                  goodput=(n_mcs,), ber=(n_mcs,), per=(n_mcs,))
    """
    cfg = cfg or FrameConfig()
    T = cfg.T
    h, noise, interf = _gen_impairments(env, 2 * T, rng)
    pil = np.ones(T, dtype=complex)
    # --- A çerçevesi: yalnızca öznitelik (pilot) gözlemi gerekir
    yA = h[:T] * pil + interf[:T, 0] + noise[:T, 0]
    feat_A = extract_features(yA, cfg)
    # --- B çerçevesi
    hB, nB, iB = h[T:], noise[T:], interf[T:]
    yB_pilots = hB * pil + iB[:, 0] + nB[:, 0]        # pilot konumları veri içeriğinden bağımsız
    feat_B = extract_features(yB_pilots, cfg)
    _, hd_hat = estimate_channel(yB_pilots, cfg)
    di = cfg.data_idx
    res = np.array([_simulate_mcs(m, hB[di], hd_hat, nB[di], iB[di], cfg, rng) for m in MCS_TABLE])
    return dict(features=feat_A, features_now=feat_B,
                goodput=res[:, 0], ber=res[:, 1], per=res[:, 2])


# ---------------------------------------------------------------------------
# Veri seti üretimi
# ---------------------------------------------------------------------------
def sample_env(rng: np.random.Generator) -> LinkEnv:
    snr = rng.uniform(-6, 36)
    u = rng.random()
    if u < 0.15:
        K = np.inf
    elif u < 0.50:
        K = rng.uniform(0, 12)
    else:
        K = None
    fd = 10 ** rng.uniform(-5, np.log10(3e-2))
    sir = rng.uniform(4, 25) if rng.random() < 0.3 else None
    return LinkEnv(snr, K, fd, sir)


def _dataset_worker(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    cfg = FrameConfig()
    X, Xn, G, B, P, E = [], [], [], [], [], []
    for _ in range(n):
        env = sample_env(rng)
        r = simulate_frame_pair(env, rng, cfg)
        X.append(r["features"]); Xn.append(r["features_now"])
        G.append(r["goodput"]); B.append(r["ber"]); P.append(r["per"])
        E.append(env.as_array())
    return [np.array(a) for a in (X, Xn, G, B, P, E)]


def generate_dataset(n_samples: int, seed: int = 0, n_jobs: int = 4, chunk: int = 250):
    """Paralel olarak sentetik AMC veri seti üretir."""
    n_chunks = int(np.ceil(n_samples / chunk))
    ss = np.random.SeedSequence(seed)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_chunks)]
    sizes = [min(chunk, n_samples - i * chunk) for i in range(n_chunks)]
    jobs = list(zip(seeds, sizes))
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            parts = pool.map(_dataset_worker, jobs)
    else:
        parts = [_dataset_worker(j) for j in jobs]
    keys = ["X", "X_now", "goodput", "ber", "per", "env"]
    return {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(keys)}


def best_mcs_labels(goodput: np.ndarray) -> np.ndarray:
    """En yüksek goodput'u veren MCS indeksi (eşitlikte en dayanıklı = en düşük indeks)."""
    return np.argmax(goodput, axis=1)


# ---------------------------------------------------------------------------
# Seçiciler
# ---------------------------------------------------------------------------
class ThresholdSelector:
    """
    Klasik eşik (look-up table) tabanlı seçici: AWGN teorisinden hedef BER için
    gereken SNR eşiklerini hesaplar, kestirilen SNR'ın (eşik + marj) sağladığı en
    yüksek oranlı MCS'yi seçer.
    """

    def __init__(self, target_ber: float = 1e-3, margin_db: float = 0.0):
        self.target_ber, self.margin_db = target_ber, margin_db
        self.thresholds = np.array([required_snr_db(m.mod, m.coded, target_ber) for m in MCS_TABLE])
        self.name = f"Eşik (AWGN tablosu{', +%.0f dB marj' % margin_db if margin_db else ''})"

    def select(self, X: np.ndarray) -> np.ndarray:
        snr = np.atleast_2d(X)[:, 0]
        feas = (snr[:, None] >= self.thresholds[None, :] + self.margin_db)
        score = np.where(feas, MCS_RATES[None, :], -1.0)
        idx = np.argmax(score, axis=1)
        none = ~feas.any(axis=1)
        idx[none] = int(np.argmin(self.thresholds))
        return idx


class FixedSelector:
    def __init__(self, mcs_name: str):
        self.idx = MCS_NAMES.index(mcs_name)
        self.name = f"Sabit {mcs_name}"

    def select(self, X):
        return np.full(len(np.atleast_2d(X)), self.idx)


class OriginalRuleSelector:
    """Orijinal notebook'taki kural: SNR < 8 dB -> BPSK, 8-14 dB -> QPSK, >= 14 dB -> 16QAM."""
    name = "Orijinal kural (8/14 dB)"

    def select(self, X):
        snr = np.atleast_2d(X)[:, 0]
        names = np.where(snr < 8, "BPSK", np.where(snr < 14, "QPSK", "16QAM"))
        return np.array([MCS_NAMES.index(n) for n in names])


class MLSelector:
    """sklearn sınıflandırıcı (MCS etiketi) veya regresör (MCS başına goodput) sarmalayıcısı."""

    def __init__(self, model, name: str, kind: str = "clf"):
        self.model, self.name, self.kind = model, name, kind

    def fit(self, X, goodput):
        if self.kind == "clf":
            self.model.fit(X, best_mcs_labels(goodput))
        else:
            self.model.fit(X, goodput)
        return self

    def select(self, X):
        X = np.atleast_2d(X)
        if self.kind == "clf":
            return np.asarray(self.model.predict(X)).astype(int)
        return np.argmax(self.model.predict(X), axis=1)


def evaluate_selection(idx: np.ndarray, goodput: np.ndarray, ber: np.ndarray, per: np.ndarray):
    r = np.arange(len(idx))
    g, b, p = goodput[r, idx], ber[r, idx], per[r, idx]
    oracle = goodput.max(axis=1)
    return dict(goodput=float(g.mean()), ber=float(b.mean()), per=float(p.mean()),
                oracle_ratio=float(g.sum() / max(oracle.sum(), 1e-12)),
                accuracy=float(np.mean(idx == best_mcs_labels(goodput))),
                per_frame_goodput=g)


# ---------------------------------------------------------------------------
# Hareketli kullanıcı senaryosu
# ---------------------------------------------------------------------------
@dataclass
class ScenarioConfig:
    n_frames: int = 400
    fc_hz: float = 2.4e9
    symbol_rate: float = 50e3
    seed: int = 7
    p_tx_w: float = 0.1            # 20 dBm verici gücü (enerji/bit hesabı için)


def mobility_scenario(sc: ScenarioConfig):
    """
    Hareketli kullanıcı + değişen parazit senaryosu (sıkıştırılmış zaman ölçeği):
      - mesafe 50 m -> 600 m -> 80 m  (yol kaybı üssü 3.5 + AR(1) gölgeleme, sigma = 3 dB)
      - hız: 3 km/h (yaya) -> 60 km/h (şehir) -> 250 km/h (hızlı tren) -> 30 km/h
      - LOS (Rician K = 6 dB) yalnızca 150 m'den yakınken
      - parazit patlamaları: çerçeve 140-180 (SIR = 10 dB), 330-360 (SIR = 6 dB)
    """
    rng = np.random.default_rng(sc.seed)
    n = sc.n_frames
    t = np.arange(n)
    d = np.interp(t, [0, 0.45 * n, n - 1], [50, 600, 80])
    sh = np.zeros(n)
    for i in range(1, n):
        sh[i] = 0.95 * sh[i - 1] + np.sqrt(1 - 0.95 ** 2) * 3.0 * rng.standard_normal()
    snr = 33.0 - 35.0 * np.log10(d / 50.0) + sh
    speed = np.select([t < 0.25 * n, t < 0.5 * n, t < 0.75 * n], [3.0, 60.0, 250.0], 30.0)
    fd = (speed / 3.6) * sc.fc_hz / 3e8 / sc.symbol_rate
    envs = []
    for i in range(n):
        K = 6.0 if d[i] < 150 else None
        sir = 10.0 if 140 <= i < 180 else (6.0 if 330 <= i < 360 else None)
        envs.append(LinkEnv(float(snr[i]), K, float(fd[i]), sir))
    info = dict(distance_m=d, snr_db=snr, speed_kmh=speed, fd_norm=fd)
    return envs, info


def run_scenario(envs, selectors, seed: int = 11, cfg: FrameConfig | None = None):
    cfg = cfg or FrameConfig()
    rng = np.random.default_rng(seed)
    X, G, B, P = [], [], [], []
    for env in envs:
        r = simulate_frame_pair(env, rng, cfg)
        X.append(r["features"]); G.append(r["goodput"]); B.append(r["ber"]); P.append(r["per"])
    X, G, B, P = map(np.array, (X, G, B, P))
    out = {}
    for s in selectors:
        idx = s.select(X)
        ev = evaluate_selection(idx, G, B, P)
        ev["idx"] = idx
        out[s.name] = ev
    oidx = best_mcs_labels(G)
    ev = evaluate_selection(oidx, G, B, P)
    ev["idx"] = oidx
    out["Kahin (Oracle)"] = ev
    return out, dict(X=X, goodput=G, ber=B, per=P)
