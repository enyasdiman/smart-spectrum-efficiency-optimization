# Akıllı Spektrum Verimliliği Optimizasyonu (Intelligent Spectrum Efficiency Optimization)

Dinamik ve adaptif kablosuz haberleşme sistemleri için **modüler Python simülasyon paketi**, **adaptif filtreleme/ekolayzasyon**, **OFDM bit yükleme** ve **Makine Öğrenmesi tabanlı Uyarlamalı Modülasyon ve Kodlama (AMC/DMC)** çerçevesi.

---

## Proje Yapısı

```text
Intelligent-Spectrum-Efficiency-Optimization-main/
├── src/
│   ├── __init__.py
│   ├── modulation.py      # BFSK (non-coherent), BPSK, QPSK, 8PSK, 16/64/256-QAM (Gray, Es=1)
│   ├── coding.py          # Hamming(7,4) FEC + blok serpiştirici (interleaver)
│   ├── channels.py        # AWGN, Jakes Rayleigh/Rician, çok yollu ISI, eş-kanal & ton paraziti
│   ├── theory.py          # Teorik AWGN, kodlu, Rayleigh/Rician BER ve Shannon kapasitesi
│   ├── filters.py         # RRC/RC darbe şekillendirme, FIR, spektral ton tespiti & çentik filtresi
│   ├── equalizers.py      # LMS, NLMS, RLS, DFE-NLMS ve Wiener MMSE ekolayzırlar
│   ├── ofdm.py            # CP-OFDM, LS / DFT-LS kanal kestirimi ve adaptif bit yükleme
│   ├── amc.py             # Çerçeve simülatörü, 13 MCS, öznitelik çıkarımı, ML & eşik seçiciler
│   └── experiments.py     # 8 deneylik uçtan uca değerlendirme ve grafik üretimi
├── results/               # Üretilen 9 analiz grafiği ve summary.json
├── data/                  # Üretilen sentetik AMC veri seti (amc_dataset.npz)
├── run_all.py             # Tüm deneyleri tek komutla çalıştıran ana betik
├── Intelligent_Spectrum_Efficiency_Optimization_Complete.ipynb  # Güncel interaktif defter
├── Intelligent_Spectrum_Efficiency_Optimization(1).ipynb        # Orijinal prototip defter
├── PROJE_RAPORU.md        # Detaylı teknik analiz ve deneysel sonuçlar raporu
├── requirements.txt       # Bağımlılıklar
└── .gitignore
```

---

## Kurulum ve Çalıştırma

### 1. Gereksinimleri Yükleyin
```bash
pip install -r requirements.txt
```

### 2. Tüm Deneyleri Tek Komutla Çalıştırın
```bash
python run_all.py
```
Bu komut:
1. 7 modülasyon için AWGN BER ve MCS spektral verimlilik analizini yapar,
2. Rayleigh & Rician sönümlemede pilot tabanlı kestirimi doğrular,
3. RRC darbe şekillendirme ve göz diyagramını üretir,
4. Welch PSD + tek taraflı çentik filtresi ile dar bantlı paraziti bastırır,
5. LMS, NLMS, RLS, DFE-NLMS ve Wiener MMSE ekolayzırları karşılaştırır,
6. CP-OFDM (LS / DFT-LS) ve alt taşıyıcı adaptif bit yüklemesini çalıştırır,
7. 12.000 çerçevelik sentetik AMC veri seti üzerinde SVM, Rastgele Orman ve MLP modellerini eğitip değerlendirir,
8. Hareketli kullanıcı + parazit senaryosunu simüle edip tüm grafikleri `results/` altına kaydeder.

### 3. İnteraktif Çalışma (Jupyter Notebook)
Güncel tüm deneyleri adım adım çalıştırmak için [Intelligent_Spectrum_Efficiency_Optimization_Complete.ipynb](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/Intelligent_Spectrum_Efficiency_Optimization_Complete.ipynb) dosyasını açabilirsiniz.

---

## Öne Çıkan Sonuçlar
- **AWGN Doğrulaması**: Teori ile ortalama göreli hata **%3.71**.
- **Parazit Bastırma**: `SIR = -10 dB` ton parazitinde BER **0.4276 $\rightarrow$ 0.00138**.
- **ML Tabanlı AMC (`Rastgele Orman Goodput Regresörü`)**: Orijinal 8/14 dB kuralına göre **+%28.7** daha yüksek ortalama goodput (**1.575 b/s/Hz**, kahin üst sınırının **%89.7**'si).
- **Hareketli Kullanıcı Senaryosu**: Bit başına enerji tüketiminde **-%11.3** tasarruf (**3.89 $\rightarrow$ 3.45 µJ/bit**).

Detaylı sonuçlar için [PROJE_RAPORU.md](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/PROJE_RAPORU.md) dosyasına bakabilirsiniz.

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) altında açık kaynaklıdır (`Copyright (c) 2026 Eda Nur Yasdıman`).
