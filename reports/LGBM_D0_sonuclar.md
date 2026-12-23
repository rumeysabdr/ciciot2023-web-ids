# LightGBM — D0 (Ham Veri) Sonuçları

- **Betik:** `scripts/04_train_lgbm.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Dengeleme:** Yok (D0). Hiperparametre araması yapılmadı; sabit varsayılan ayarlar:
  `n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1, n_jobs=-1, verbose=-1`, `random_state=seed`
- **Değerler:** Tohumlar arası ortalama ± standart sapma.
- **Not:** Tablodaki sınıf bazlı FPR, o sınıf için bire-karşı-diğerleri FP/(FP+TN) değeridir (`metrics.py`). `BenignTraffic` satırındaki FPR, saldırıların Normal sanılma oranıdır; Normal trafiğin saldırı sanılma oranı her senaryonun özetindeki "Yanlış alarm oranı" satırındadır.

## Dengeli Normal senaryo (`balanced`) — 10 tohum

- **Makro-F1:** 0.772 ± 0.008
- **MCC:** 0.807 ± 0.005
- **Web saldırıları ortalama recall:** 0.720 ± 0.009
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 2.51 ± 0.24 %
- **Ortalama eğitim süresi:** 1.8 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.975 ± 0.002 | 0.962 ± 0.003 | 0.969 ± 0.001 | 0.997 ± 0.000 | 0.0382 ± 0.0029 |
| `Uploading_Attack` | 0.569 ± 0.035 | 0.822 ± 0.027 | 0.672 ± 0.024 | 0.715 ± 0.027 | 0.0032 ± 0.0006 |
| `Backdoor_Malware` | 0.664 ± 0.023 | 0.773 ± 0.016 | 0.714 ± 0.016 | 0.823 ± 0.015 | 0.0136 ± 0.0012 |
| `XSS` | 0.646 ± 0.020 | 0.661 ± 0.023 | 0.653 ± 0.016 | 0.797 ± 0.012 | 0.0279 ± 0.0030 |
| `SqlInjection` | 0.859 ± 0.010 | 0.809 ± 0.013 | 0.833 ± 0.009 | 0.936 ± 0.004 | 0.0239 ± 0.0020 |
| `CommandInjection` | 0.756 ± 0.017 | 0.715 ± 0.014 | 0.735 ± 0.013 | 0.875 ± 0.007 | 0.0369 ± 0.0024 |
| `BrowserHijacking` | 0.823 ± 0.009 | 0.829 ± 0.009 | 0.826 ± 0.005 | 0.931 ± 0.005 | 0.0227 ± 0.0016 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `Uploading_Attack` | `CommandInjection` | 18.4 | 345 |
| `XSS` | `CommandInjection` | 15.1 | 874 |
| `Uploading_Attack` | `XSS` | 10.3 | 194 |
| `Backdoor_Malware` | `CommandInjection` | 9.7 | 470 |
| `CommandInjection` | `XSS` | 9.2 | 750 |
| `Backdoor_Malware` | `XSS` | 9.1 | 439 |
| `Backdoor_Malware` | `SqlInjection` | 7.0 | 339 |
| `BrowserHijacking` | `BenignTraffic` | 6.5 | 575 |

![Hata matrisi](figures/LGBM_balanced_hata_matrisi.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`) — 10 tohum

- **Makro-F1:** 0.646 ± 0.010
- **MCC:** 0.715 ± 0.014
- **Web saldırıları ortalama recall:** 0.550 ± 0.006
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 0.93 ± 0.40 %
- **Ortalama eğitim süresi:** 5.4 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.991 ± 0.004 | 0.976 ± 0.002 | 0.984 ± 0.002 | 0.995 ± 0.003 | 0.2388 ± 0.0192 |
| `Uploading_Attack` | 0.355 ± 0.046 | 0.351 ± 0.075 | 0.349 ± 0.052 | 0.220 ± 0.043 | 0.0032 ± 0.0011 |
| `Backdoor_Malware` | 0.541 ± 0.017 | 0.650 ± 0.059 | 0.590 ± 0.031 | 0.526 ± 0.077 | 0.0035 ± 0.0009 |
| `XSS` | 0.500 ± 0.027 | 0.567 ± 0.021 | 0.531 ± 0.011 | 0.513 ± 0.027 | 0.0055 ± 0.0007 |
| `SqlInjection` | 0.724 ± 0.013 | 0.810 ± 0.033 | 0.764 ± 0.018 | 0.766 ± 0.058 | 0.0033 ± 0.0008 |
| `CommandInjection` | 0.585 ± 0.028 | 0.666 ± 0.041 | 0.622 ± 0.023 | 0.582 ± 0.076 | 0.0060 ± 0.0013 |
| `BrowserHijacking` | 0.593 ± 0.038 | 0.807 ± 0.030 | 0.683 ± 0.027 | 0.646 ± 0.062 | 0.0031 ± 0.0006 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `BrowserHijacking` | `BenignTraffic` | 30.3 | 2.666 |
| `Uploading_Attack` | `BenignTraffic` | 26.6 | 501 |
| `Uploading_Attack` | `XSS` | 23.8 | 448 |
| `CommandInjection` | `BenignTraffic` | 22.4 | 1.822 |
| `XSS` | `BenignTraffic` | 22.2 | 1.283 |
| `SqlInjection` | `BenignTraffic` | 21.8 | 1.715 |
| `Backdoor_Malware` | `BenignTraffic` | 18.8 | 907 |
| `XSS` | `CommandInjection` | 11.1 | 639 |

![Hata matrisi](figures/LGBM_realistic_hata_matrisi.png)

