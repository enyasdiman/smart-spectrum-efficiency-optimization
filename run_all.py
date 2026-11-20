"""
Akıllı Spektrum Verimliliği Optimizasyonu — Tüm Deneylerin Uçtan Uca Çalıştırıcısı.

Kullanım:
    python run_all.py
"""
from __future__ import annotations

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import experiments as exp  # noqa: E402


def main():
    t_total = time.time()
    print("=== Akıllı Spektrum Verimliliği Optimizasyonu: Tüm Deneyler Başlatılıyor ===")

    results = {}

    print("\n[1/8] AWGN BER & Spektral Verimlilik Deneyi...")
    results["ber_awgn"] = exp.exp_ber_awgn()
    print(f"      -> Ortalama göreli teori-simülasyon hatası: {results['ber_awgn']['mean_rel_err']*100:.2f}%")

    print("\n[2/8] Rayleigh & Rician Sönümlemeli Kanal Deneyi (Pilot Kestirimi vs CSI Yok)...")
    results["fading"] = exp.exp_fading()

    print("\n[3/8] RRC/RC Darbe Şekillendirme ve Spektral Verimlilik Deneyi...")
    results["pulse_shaping"] = exp.exp_pulse_shaping()

    print("\n[4/8] Dar Bantlı Parazit Tespiti ve Çentik Filtreleme Deneyi...")
    results["interference"] = exp.exp_interference()

    print("\n[5/8] Adaptif Ekolayzırlar (LMS, NLMS, RLS, DFE, MMSE) Deneyi...")
    results["equalizers"] = exp.exp_equalizers()
    print("      -> Son MSE:", {k: round(v, 4) for k, v in results["equalizers"]["final_mse"].items()})

    print("\n[6/8] OFDM (LS / DFT-LS Kanal Kestirimi) ve Adaptif Bit Yükleme Deneyi...")
    results["ofdm"] = exp.exp_ofdm()

    print("\n[7/8] ML Tabanlı Akıllı Modülasyon ve Kodlama Seçimi (AMC/DMC) Deneyi...")
    amc_res = exp.exp_amc_ml(n_samples=12000, seed=0, n_jobs=4)
    best_selector = amc_res.pop("_best_selector")
    results["amc_ml"] = amc_res
    print(f"      -> En iyi ML seçici: {amc_res['best']}")
    for name, metrics in amc_res["test_table"].items():
        print(f"         - {name:38s}: Goodput={metrics['goodput']:.3f} b/s/Hz | "
              f"PER={metrics['per']*100:5.1f}% | Kahin Oranı={metrics['oracle_ratio']*100:5.1f}%")

    print("\n[8/8] Hareketli Kullanıcı & Değişen Parazit Senaryosu...")
    results["mobility"] = exp.exp_mobility(best_selector)
    for name, metrics in results["mobility"]["summary"].items():
        print(f"         - {name:38s}: {metrics['throughput_kbps']:.1f} kbps | "
              f"PER={metrics['per']*100:5.1f}% | Enerji={metrics['energy_uJ_per_bit']:.2f} uJ/bit")

    summary_path = exp.save_summary(results, "summary.json")
    print(f"\n=== Tüm deneyler {time.time() - t_total:.1f} saniyede tamamlandı. ===")
    print(f"Özet JSON: {summary_path}")
    print(f"Grafikler: {exp.RESULTS}")


if __name__ == "__main__":
    main()
