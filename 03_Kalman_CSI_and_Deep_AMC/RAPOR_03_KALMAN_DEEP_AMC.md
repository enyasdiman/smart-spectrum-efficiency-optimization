# Rapor 3: Jakes Wiener-LMMSE Kanal Kestirimi & PyTorch 1D-CNN Ham I/Q AMC

**Kod:** [run_kalman_deep_amc.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/03_Kalman_CSI_and_Deep_AMC/run_kalman_deep_amc.py)  
**Grafik:** [kalman_deep_amc_results.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/03_Kalman_CSI_and_Deep_AMC/results/kalman_deep_amc_results.png)

---

## 1. Amaç ve Yöntem
1. **Jakes Wiener-LMMSE Pilot Enterpolasyonu (`jakes_lmmse_estimate`)**: Ana projedeki doğrusal pilot enterpolasyonu yerine Jakes otokorelasyon matrisi $R(\Delta t) = J_0(2\pi f_D T_s \Delta t)$ ve gürültü varyansı $N_0$'ı kullanan kapalı-form LMMSE kestiricisi uygulandı.
2. **PyTorch 1D-CNN (`PilotCNN`)**: 59 pilot sembolünün ham $(I, Q)$ dizisini 2 katmanlı 1B evrişim ağıyla işleyip özet özniteliklerle birleştirerek 13 MCS için beklenen goodput'u uçtan uca tahmin eden derin ağ eğitildi (3.500 örnek, 25 dönem, Cosine Annealing LR).

---

## 2. Deneysel Sonuçlar

### 2.1. Yüksek Doppler Kanal Kestirimi (16-QAM, $E_s/N_0 = 20$ dB)
| Normalize Doppler ($f_D T_s$) | Doğrusal Enterpolasyon BER | Jakes Wiener-LMMSE BER | İyileşme |
| :---: | :---: | :---: | :---: |
| $1.0 \times 10^{-4}$ | `1.688e-2` | **`1.396e-2`** | -%17.3 hata |
| $1.0 \times 10^{-3}$ | `2.085e-2` | **`1.840e-2`** | -%11.7 hata |
| $6.0 \times 10^{-3}$ | `3.145e-2` | **`2.370e-2`** | -%24.6 hata |
| $1.0 \times 10^{-2}$ | `3.513e-2` | **`2.589e-2`** | -%26.3 hata |
| $1.5 \times 10^{-2}$ | `6.177e-2` | **`2.896e-2`** | **-%53.1 hata** |

### 2.2. Ham I/Q 1D-CNN vs Öznitelik Tabanlı AMC (Test Kümesi)
| Seçici | Test Goodput (b/s/Hz) | PER | Kahin Oranı |
| :--- | :---: | :---: | :---: |
| Eşik (AWGN Tablosu) | 1.2646 | %57.43 | %74.88 |
| **PyTorch 1D-CNN (Ham I/Q + Öznitelik)** | **1.4299** | **%47.52** | **%84.66** |
| Rastgele Orman (4 Öznitelik) | **1.5323** | **%45.97** | **%90.72** |
| Kahin (Oracle) | 1.6890 | %38.10 | %100.00 |

**Bulgu:** `3.500` örneklik veri bütçesinde fiziksel olarak tanımlı 4 özet öznitelik kullanan `Rastgele Orman` (`%90.72`) veri verimliliğinde önde kalırken, `PyTorch 1D-CNN` doğrudan ham I/Q pilotlarından **%84.66** kahin oranına ulaşarak klasik eşik seçiciyi (**+%13.1**) geride bırakmıştır.
