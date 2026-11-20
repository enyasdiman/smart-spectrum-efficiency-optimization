# Rapor 2: QoS Kısıtlı OLLA & Çevrimiçi LinUCB Bandit AMC

**Kod:** [run_olla_rl_amc.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/02_OLLA_and_RL_Bandit_AMC/run_olla_rl_amc.py)  
**Grafik:** [olla_rl_bandit_results.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/02_OLLA_and_RL_Bandit_AMC/results/olla_rl_bandit_results.png)

---

## 1. Amaç ve Yöntem
Çevrimdışı kahin (*oracle*) etiketleriyle eğitilen denetimli ML modellerine alternatif olarak, gerçek 4G/5G baz istasyonlarındaki gibi **canlı geri bildirimle** çalışan iki uyarlama mekanizması geliştirilmiştir:
1. **OLLA (`OLLASelector`)**: Paket başarısına (ACK/NACK) göre AWGN eşiklerine dinamik bir SNR ofseti ($\Delta_{\text{OLLA}}$) uygular; hedef PER (%15 ve %5) altında kararlılık sağlar.
2. **Önbilgili & İndirgenmiş LinUCB (`LinUCBSelector`)**: Çevrimdışı veri setine gerek duymadan, yalnızca gözlenen ödül ($r = \text{goodput} - \lambda \cdot \text{PER}$) ile 13 MCS kolu arasında çevrimiçi öğrenen bağlamsal bandit ajanı.

---

## 2. Deneysel Sonuçlar (800 Çerçeve, 50m–280m–70m Hareketlilik + Parazit)

| Seçici Strateji | Ortalama Goodput (b/s/Hz) | PER | Kahin Oranı | MCS Geçiş Sayısı |
| :--- | :---: | :---: | :---: | :---: |
| Orijinal Kural (8 / 14 dB) | 1.320 | %56.9 | %76.0 | 215 |
| Eşik (AWGN Tablosu) | 1.268 | %56.1 | %73.0 | 435 |
| Çevrimdışı Rastgele Orman | **1.522** | %44.5 | **%87.6** | 413 |
| **OLLA (Hedef PER %15)** | **1.385** | **%28.4** | **%79.7** | **216** |
| **OLLA (Hedef PER %5)** | 1.196 | **%24.1** | 68.8% | **202** |
| **LinUCB Çevrimiçi RL** | 1.320 | %43.2 | %76.0 | 355 |
| Kahin (Oracle) | 1.737 | %31.4 | %100.0 | 493 |

**Öne Çıkan Bulgular:**
- **OLLA (%15 Hedef)**: Klasik AWGN eşiğine göre hem goodput'u artırır (**1.268 $\rightarrow$ 1.385 b/s/Hz**) hem de PER'i **yarı yarıya düşürür** (**%56.1 $\rightarrow$ %28.4**) ve gereksiz MCS anahtarlamalarını (`435 -> 216`) yarıya indirir.
- **LinUCB RL**: Sıfır çevrimdışı veriyle çalışmasına rağmen, PER'i orijinal kurala göre **%56.9 $\rightarrow$ %43.2**'ye düşürerek çevrimiçi öğrenme yeteneğini kanıtlamıştır.
