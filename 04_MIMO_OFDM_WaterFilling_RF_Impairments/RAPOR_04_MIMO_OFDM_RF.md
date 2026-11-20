# Rapor 4: 2×2 MIMO-OFDM, Water-Filling & RF Donanım Bozulmaları

**Kod:** [run_mimo_ofdm_rf.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/04_MIMO_OFDM_WaterFilling_RF_Impairments/run_mimo_ofdm_rf.py)  
**Grafik:** [mimo_ofdm_rf_results.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/04_MIMO_OFDM_WaterFilling_RF_Impairments/results/mimo_ofdm_rf_results.png)

---

## 1. Amaç ve Yöntem
SISO-OFDM yapısını çok antenli ve donanım-gerçekçi bir seviyeye taşımak için:
1. **2×2 MIMO-OFDM (`N=64, CP=16, L=4`)**: SISO-OFDM, **2×2 Alamouti STBC** (uzaysal çeşitleme) ve **2×2 Uzaysal Çoğullama + MMSE Alıcı** karşılaştırıldı.
2. **Water-Filling Güç Tahsisi (`water_filling`)**: 8 yollu kanalda alt taşıyıcı kazançlarına göre optimal su-doldurma güç dağılımı eşit güçle kıyaslandı.
3. **RF Donanım Bozulmaları**: **Rapp SSPA** güç yükselteci doğrusal olmaması ($\text{IBO} \in \{3, 6, 10\}$ dB) ve **Taşıyıcı Frekans Kayması (CFO)** ($\Delta f / \Delta f_{\text{sc}} = 0.06$) ile CP korelasyonu (Van de Beek) tabanlı kör CFO telafisi 64-QAM OFDM üzerinde test edildi.

---

## 2. Deneysel Sonuçlar
- **2×2 Alamouti STBC vs SISO ($12$ dB SNR)**: BER değeri `2.77e-2`'den **`1.95e-4`**'e (**~142 kat iyileşme**) düştü.
- **2×2 Uzaysal Çoğullama (MMSE, $18$ dB SNR)**: Verim **`3.17 b/s/Hz`** değerine ulaştı (Alamouti: `1.60 b/s/Hz`).
- **Water-Filling ($0$ dB SNR)**: Shannon kapasitesi `0.852 b/s/Hz`'den **`0.992 b/s/Hz`**'e (**+%16.4** kazanç) çıktı.
- **CFO Telafisi (64-QAM OFDM, $24$ dB SNR)**: Telafisiz `BER = 0.4151` iken CP tabanlı telafi ile **`BER = 0.00546`** (**~76 kat iyileşme**) elde edildi; Rapp SSPA'da $\text{IBO} \ge 10$ dB'nin yüksek dereceli QAM için kritik olduğu doğrulandı.
