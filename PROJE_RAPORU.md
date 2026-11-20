# Akıllı Spektrum Verimliliği Optimizasyonu — Teknik Proje Raporu

## 1. Yönetici Özeti

Bu projede, başlangıçta tek bir Jupyter Notebook ([Intelligent_Spectrum_Efficiency_Optimization(1).ipynb](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/Intelligent_Spectrum_Efficiency_Optimization(1).ipynb)) olarak kurgulanan ve kritik matematiksel/algoritmik hatalar içeren prototip; modüler, doğrulanmış ve **Makine Öğrenmesi tabanlı Dinamik Modülasyon ve Kodlama (AMC/DMC)** yeteneğine sahip uçtan uca bir kablosuz haberleşme simülasyon çerçevesine dönüştürülmüştür.

**Temel Kazanımlar:**
- **Teori-Simülasyon Tutarlılığı**: 7 modülasyon şemasının (`BFSK`, `BPSK`, `QPSK`, `8PSK`, `16QAM`, `64QAM`, `256QAM`) AWGN simülasyonları kapalı-form teorik eğrilerle ortalama **%3.71** göreli hata ile örtüştürüldü.
- **Sönümleme ve Ekolayzır Düzeltmeleri**: Orijinal notebook'taki `BER ≈ 0.5` ve `LMS NaN/ıraksama` sorunları giderildi; **NLMS**, **RLS**, **DFE** ve **Wiener MMSE** eklendi.
- **Parazit Bastırma**: Spektral izleme + tek taraflı karmaşık çentik filtresi ile `SIR = -10 dB` ton parazitinde QPSK BER değeri **0.4276**'dan **0.00138**'e (~310 kat iyileşme) düşürüldü.
- **ML Tabanlı Akıllı AMC**: 12.000 çerçevelik sentetik bağlantı veri seti üzerinde eğitilen **Rastgele Orman Goodput Regresörü**, orijinal 8/14 dB kuralına kıyasla ortalama goodput'u **1.224 b/s/Hz**'den **1.575 b/s/Hz**'e (**+%28.7** artış, kahin/oracle üst sınırının **%89.7**'si) çıkardı.
- **Hareketli Kullanıcı Senaryosu**: 50 m–600 m–80 m mesafe, 3–250 km/h hız ve ani parazit patlamaları altında veri hızı **25.7 kbps → 29.0 kbps**'e yükselirken bit başına enerji tüketimi **3.89 µJ/bit → 3.45 µJ/bit** (**-%11.3**) seviyesine indirildi.

---

## 2. Orijinal Prototipte Tespit Edilen ve Giderilen Hatalar

| Bileşen | Orijinal Sorun | Uygulanan Çözüm |
| :--- | :--- | :--- |
| **AWGN & BPSK SNR Tanımı** | Gerçel BPSK'ya gerçel gürültü verilmesi diğer karmaşık şemalarla 3 dB'lik $E_s/N_0$ tutarsızlığı yaratıyordu. | Tüm doğrusal kümelenmeler $E_s = 1$ ve karmaşık temel bantta tanımlandı ([src/modulation.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/modulation.py), [src/channels.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/channels.py)). |
| **LMS Ekolayzır** | `y = w^H x` için güncelleme `w + mu * e * conj(x)` yazılmıştı (yanlış gradyan işareti $\rightarrow$ ıraksama/NaN) ve karar gecikmesi yoktu. | Doğru karmaşık gradyan `w += step * x * conj(e)` ve karar gecikmesi (`delay = L // 2`) eklendi; eğitim + karar-yönlendirmeli (DD) mod kuruldu ([src/equalizers.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/equalizers.py)). |
| **Rayleigh Kanalda CSI Eksikliği** | Sembolden sembole bağımsız (i.i.d.) Rayleigh kanalda ekolayzırsız/pilotsuz alım yapıldığı için BER $\approx 0.5$ çıkıyordu. | Zaman-korelasyonlu Clarke/Jakes sönümleme modeli ve çerçeve içi pilot tabanlı uyarlamalı kanal kestirimi eklendi ([src/amc.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/amc.py)). |
| **Klasik Eşikler** | Sadece SNR `< 8 dB` / `8–14 dB` / `>= 14 dB` sabit kuralları kullanılıyordu; Doppler ve parazit dikkate alınmıyordu. | 13 MCS'li (kodlu/kodsuz) yapı ve 4 pilot özniteliği (`snr_est_db`, `pilot_corr`, `fading_cv`, `fade_q10_db`) ile ML seçiciler geliştirildi. |

---

## 3. Mimari ve Modül Yapısı

- [src/modulation.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/modulation.py): Gray kodlu `LinearModem` (`BPSK`, `QPSK`, `8PSK`, `16QAM`, `64QAM`, `256QAM`) ve eş-evresiz `NoncoherentBFSK`.
- [src/coding.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/coding.py): `Hamming(7,4)` FEC ($R = 4/7$) ve sabit tohumlu blok serpiştirici (*interleaver*).
- [src/channels.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/channels.py): AWGN, Jakes Rayleigh/Rician sönümleme, çok yollu statik/zamanla değişen ISI kanalları, eş-kanal QPSK ve dar bantlı ton parazitleri.
- [src/theory.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/theory.py): AWGN, Hamming(7,4) kodlu, Rayleigh ve Rician kapalı-form/sayısal BER eğrileri ile Shannon kapasitesi.
- [src/filters.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/filters.py): RRC/RC darbe şekillendirme, uyumlu filtre, FIR (LPF/HPF/BPF) tasarımı, Welch PSD tabanlı ton tespiti ve karmaşık çentik filtresi.
- [src/equalizers.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/equalizers.py): `LMS`, `NLMS`, `RLS`, `DFE-NLMS` ve kapalı-form `Wiener MMSE`.
- [src/ofdm.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/ofdm.py): CP-OFDM modülasyonu, LS ve DFT-gürültü gidermeli kanal kestirimi, alt taşıyıcı bazında adaptif bit yükleme.
- [src/amc.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/amc.py): Çerçeve çifti simülatörü (geri besleme gecikmesi modelli), 12.000 örneklik sentetik veri üretici, kural/eşik/ML seçiciler ve hareketli kullanıcı senaryosu.
- [src/experiments.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/src/experiments.py) ve [run_all.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/run_all.py): 8 deneyin tamamını çalıştırıp `results/` klasörüne 9 adet grafik ve `summary.json` kaydeden boru hattı.

---

## 4. Deneysel Sonuçlar

### 4.1. Darbe Şekillendirme ve Spektral Sıkıştırma
| Filtre | %99 İşgal Edilen Bant Genişliği ($f/R_s$) | QPSK Spektral Verimlilik (b/s/Hz) | Gürültüsüz EVM |
| :--- | :---: | :---: | :---: |
| Dikdörtgen (filtresiz) | 6.875 | 0.291 | — |
| RRC ($\beta = 1.0$) | 1.633 | 1.225 | 0.00044 |
| RRC ($\beta = 0.5$) | 1.266 | 1.580 | 0.00059 |
| RRC ($\beta = 0.35$) | 1.164 | 1.718 | 0.00204 |
| RRC ($\beta = 0.2$) | 1.070 | 1.869 | 0.00761 |

### 4.2. Adaptif Ekolayzırlar (Statik ISI ve Zamanla Değişen Kanal)
- **Statik 3 yollu ISI kanalı** ($E_s/N_0 = 25$ dB, Wiener MMSE sınırı):
  - Orijinal hatalı LMS: Iraksama (`MSE = 1e6`)
  - Düzeltilmiş `LMS (μ=0.02)`: **0.0045** | `NLMS (μ=0.3)`: **0.0047** | `DFE-NLMS (11+3)`: **0.0043** | `RLS (λ=0.99)`: **0.0041**
- **Zamanla değişen 3 yollu kanal** ($E_s/N_0 = 20$ dB, $f_D T_s = 3\times 10^{-4}$):
  - `NLMS (μ=0.3)` BER: **0.1896** $\rightarrow$ `RLS (λ=0.99)` BER: **0.0077** (~25 kat daha düşük hata).

### 4.3. ML Tabanlı Akıllı AMC/DMC (Test Kümesi: 1.800 Çerçeve)
| Seçici Strateji | Ortalama Goodput (b/s/Hz) | Paket Hata Oranı (PER) | Kahin (Oracle) Oranı | Çıkarım Gecikmesi (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Sabit `BPSK` | 0.557 | %40.4 | %31.7 | — |
| Sabit `16QAM` | 0.998 | %73.3 | %56.8 | — |
| Orijinal Kural (8 / 14 dB) | 1.224 | %56.7 | %69.7 | — |
| Eşik (AWGN tablosu) | 1.290 | %55.7 | %73.5 | — |
| Eşik (AWGN + 3 dB marj) | 1.373 | %43.7 | %78.2 | — |
| `SVM (RBF)` Sınıflandırıcı | 1.562 | %43.1 | %89.0 | 0.414 |
| `Rastgele Orman` Sınıflandırıcı | 1.543 | %43.7 | %87.9 | 30.076 |
| `MLP` Sınıflandırıcı | 1.548 | %43.3 | %88.2 | 0.203 |
| `MLP` Goodput Regresörü | 1.563 | %42.2 | %89.0 | **0.165** |
| **`Rastgele Orman` Goodput Regresörü** | **1.575** | **%42.2** | **%89.7** | 29.601 |
| Kahin (Oracle Üst Sınırı) | 1.756 | %35.1 | %100.0 | — |

### 4.4. Hareketli Kullanıcı & Parazit Senaryosu (400 Çerçeve, $R_s = 50$ kBd)
| Strateji | Ortalama Veri Hızı (kbps) | PER | Enerji / Bit (µJ/bit) |
| :--- | :---: | :---: | :---: |
| Sabit `BPSK` | 14.5 | %69.0 | 6.91 |
| Sabit `16QAM` | 18.1 | %90.3 | 5.51 |
| Orijinal Kural (8 / 14 dB) | 25.7 | %78.0 | 3.89 |
| Eşik (AWGN tablosu) | 26.1 | %72.4 | 3.82 |
| Eşik (AWGN + 3 dB marj) | 28.3 | %65.0 | 3.54 |
| **Rastgele Orman Goodput Regresörü** | **29.0** | **%70.1** | **3.45** |
| Kahin (Oracle) | 34.4 | %64.8 | 2.91 |

---

## 5. Üretilen Görseller (`results/`)
1. [01_ber_awgn_ve_spektral_verimlilik.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/01_ber_awgn_ve_spektral_verimlilik.png)
2. [02_sonumleme_ber.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/02_sonumleme_ber.png)
3. [03_darbe_sekillendirme_spektrum.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/03_darbe_sekillendirme_spektrum.png)
4. [04_parazit_centik_filtre.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/04_parazit_centik_filtre.png)
5. [05_adaptif_ekolayzirlar.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/05_adaptif_ekolayzirlar.png)
6. [06_ofdm_bit_yukleme.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/06_ofdm_bit_yukleme.png)
7. [07_ml_amc_karsilastirma.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/07_ml_amc_karsilastirma.png)
8. [08_ml_karisiklik_matrisi.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/08_ml_karisiklik_matrisi.png)
9. [09_hareketli_kullanici_senaryosu.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/results/09_hareketli_kullanici_senaryosu.png)
