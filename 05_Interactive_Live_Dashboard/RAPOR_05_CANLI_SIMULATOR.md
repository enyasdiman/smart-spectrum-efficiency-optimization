# Rapor 5: Etkileşimli Canlı Spektrum & AMC Simülatörü

**Kod:** [live_spectrum_simulator.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/05_Interactive_Live_Dashboard/live_spectrum_simulator.py)  
**Önizleme:** [live_simulator_preview.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/05_Interactive_Live_Dashboard/results/live_simulator_preview.png)

---

## 1. Özellikler
Kullanıcılar tek komutla (`python 05_Interactive_Live_Dashboard/live_spectrum_simulator.py`) açılan pencerede şu parametreleri gerçek zamanlı değiştirebilir:
- **SNR (dB)** `[-2, 32]`
- **Doppler ($f_D T_s \times 10^{-3}$)** `[0.1, 15.0]`
- **Ton Paraziti SIR (dB)** `[-10, 26]`
- **RRC Roll-off $\beta$** `[0.15, 0.95]`
- **Çentik Filtresi Aktif / Pasif**

Her kaydırıcı hareketinde eğitilmiş **Rastgele Orman Goodput Regresörü** anlık pilot özniteliklerinden en uygun MCS'yi seçer ve **Takımyıldız Diyagramı**, **Spektrum Yoğunluğu (PSD)** ile **Göz Diyagramı** anlık olarak güncellenir.
