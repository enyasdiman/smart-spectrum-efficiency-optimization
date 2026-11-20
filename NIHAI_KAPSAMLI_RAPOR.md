# Akıllı Spektrum Verimliliği Optimizasyonu — Nihai Kapsamlı Rapor

Bu rapor, ana simülasyon çekirdeği ([src/](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src), [PROJE_RAPORU.md](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/PROJE_RAPORU.md)) ile onu tamamlayan **5 bağımsız ileri geliştirme modülünün** tüm bulgularını tek bir çatı altında birleştirir.

---

## 1. Genel Mimari ve Çalışma Özeti

| Bölüm | Klasör / Dosya | Odak Noktası | Öne Çıkan Sayısal Sonuç |
| :--- | :--- | :--- | :--- |
| **Ana Çekirdek** | [src/](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src) & [run_all.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/run_all.py) | Teorik doğrulama, RRC, Çentik, LMS/RLS/DFE, OFDM, ML-AMC | AWGN hata **%3.71**; Ton çentik **0.4276 $\rightarrow$ 0.00138**; RF-AMC **1.575 b/s/Hz** (**+%28.7**) |
| **Geliştirme 1** | [01_Soft_LLR_Convolutional_HARQ](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/01_Soft_LLR_Convolutional_HARQ/RAPOR_01_SOFT_FEC_HARQ.md) | Soft-LLR + $K=5$ Viterbi + Chase-HARQ | 16-QAM kodlama kazancı **+8 dB**; Rayleigh 10 dB PER **%33.6 $\rightarrow$ %0.0** |
| **Geliştirme 2** | [02_OLLA_and_RL_Bandit_AMC](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/02_OLLA_and_RL_Bandit_AMC/RAPOR_02_OLLA_RL_BANDIT.md) | OLLA (Dış Döngü) & Çevrimiçi LinUCB RL | OLLA (%15) ile PER **%56.1 $\rightarrow$ %28.4** ve **1.385 b/s/Hz** goodput |
| **Geliştirme 3** | [03_Kalman_CSI_and_Deep_AMC](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/03_Kalman_CSI_and_Deep_AMC/RAPOR_03_KALMAN_DEEP_AMC.md) | Jakes Wiener-LMMSE & PyTorch 1D-CNN | $f_D T_s = 1.5\times 10^{-2}$ BER **-%53.1** (`2.90e-2`); 1D-CNN **%84.7** Kahin |
| **Geliştirme 4** | [04_MIMO_OFDM_WaterFilling_RF_Impairments](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/04_MIMO_OFDM_WaterFilling_RF_Impairments/RAPOR_04_MIMO_OFDM_RF.md) | 2×2 Alamouti / SM, Water-Filling, PA & CFO | Alamouti **~142×** BER kazancı; 2×2 SM **3.17 b/s/Hz**; CFO telafisi **~76×** BER |
| **Geliştirme 5** | [05_Interactive_Live_Dashboard](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/05_Interactive_Live_Dashboard/RAPOR_05_CANLI_SIMULATOR.md) | Canlı etkileşimli simülatör | Gerçek zamanlı takımyıldız, PSD, göz diyagramı ve ML-AMC seçimi |

---

## 2. Nasıl Çalıştırılır?
- **Ana deneyler (8 aşama):** `python run_all.py`
- **Geliştirme 1:** `python 01_Soft_LLR_Convolutional_HARQ/run_soft_fec_harq.py`
- **Geliştirme 2:** `python 02_OLLA_and_RL_Bandit_AMC/run_olla_rl_amc.py`
- **Geliştirme 3:** `python 03_Kalman_CSI_and_Deep_AMC/run_kalman_deep_amc.py`
- **Geliştirme 4:** `python 04_MIMO_OFDM_WaterFilling_RF_Impairments/run_mimo_ofdm_rf.py`
- **Geliştirme 5 (Canlı GUI):** `python 05_Interactive_Live_Dashboard/live_spectrum_simulator.py`
