# Rapor 1: Yumuşak Kararlı (Soft-LLR) Demodülasyon + Konvolüsyonel Viterbi FEC + Chase-HARQ

**Kod:** [run_soft_fec_harq.py](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/01_Soft_LLR_Convolutional_HARQ/run_soft_fec_harq.py)  
**Grafik:** [soft_fec_harq_results.png](file:///C:/Users/enyas/Desktop/Intelligent-Spectrum-Efficiency-Optimization-main/01_Soft_LLR_Convolutional_HARQ/results/soft_fec_harq_results.png)

---

## 1. Amaç ve Yöntem
Ana projedeki sert kararlı (`hard-decision`) `Hamming(7,4)` kodlamanın ötesine geçmek için:
1. **Max-Log-MAP LLR Çıkarıcı (`compute_llr`)**: Alınan sembollerin takımyıldız noktalarına olan Öklid uzaklıklarından ve kanal kazancı $|h|^2$'den bit bazında log-olabilirlik oranları (LLR) hesaplandı.
2. **$K=5$ ($R=1/2$) Konvolüsyonel Kod & Yumuşak Viterbi (`ConvCodeK5`)**: Üreteç polinomları $(23_8, 35_8)$ ($d_{\text{free}} = 7$) ile kodlanan çerçeveler vektörize yumuşak-karar Viterbi algoritmasıyla çözüldü.
3. **Chase Combining HARQ**: Hatalı çözülen paketler en fazla 3 iletime kadar yeniden gönderildi ve bağımsız blok-Rayleigh sönümlemeli iletimlerin LLR değerleri toplanarak birleştirildi.

---

## 2. Deneysel Sonuçlar

### 2.1. AWGN Kanalında Kodlama Kazancı ($\text{BER} \le 10^{-3}$ Eşiği)
| Kodlama Yöntemi | QPSK Eşiği ($E_s/N_0$) | 16-QAM Eşiği ($E_s/N_0$) | 16-QAM Kazancı |
| :--- | :---: | :---: | :---: |
| Kodsuz | 10 dB | 17 dB | — |
| `Hamming(7,4)` Sert Karar | 8 dB | 14 dB | +3 dB |
| Konvolüsyonel $K=5$ Sert Viterbi | 5 dB | 12 dB | +5 dB |
| **Konvolüsyonel $K=5$ Yumuşak Viterbi (LLR)** | **4 dB** | **9 dB** | **+8 dB** |

### 2.2. Rayleigh Sönümlemede Chase-HARQ (16-QAM, Maks. 3 İletim)
| Ortalama $E_s/N_0$ | PER (HARQ Yok) | PER (Chase-HARQ) | Etkin Goodput (HARQ Yok) | Etkin Goodput (Chase-HARQ) |
| :---: | :---: | :---: | :---: | :---: |
| 4 dB | %91.2 | **%30.0** | 0.17 b/s/Hz | **0.54 b/s/Hz** |
| 6 dB | %73.2 | **%11.6** | 0.52 b/s/Hz | **0.83 b/s/Hz** |
| 8 dB | %53.2 | **%1.6** | 0.91 b/s/Hz | **1.16 b/s/Hz** |
| 10 dB | %33.6 | **%0.0** | 1.29 b/s/Hz | **1.43 b/s/Hz** |
| 12 dB | %21.2 | **%0.0** | 1.53 b/s/Hz | **1.60 b/s/Hz** |

**Sonuç:** Yumuşak LLR + Viterbi ile 16-QAM'de **8 dB** kodlama kazancı sağlanmış, Chase-HARQ ile Rayleigh sönümlemede `8–10 dB` SNR bandında PER **%33.6–53.2** seviyelerinden **%0.0–1.6** seviyesine indirilmiştir.
