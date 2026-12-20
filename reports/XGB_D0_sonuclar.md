# XGBoost — D0 (Ham Veri) Sonuçları

- **Betik:** `scripts/04_train_xgb.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Dengeleme:** Yok (D0). Hiperparametre araması yapılmadı; sabit varsayılan ayarlar:
  `n_estimators=100, max_depth=6, learning_rate=0.3, tree_method=hist, eval_metric=mlogloss, n_jobs=-1`, `random_state=seed`
- **Değerler:** Tohumlar arası ortalama ± standart sapma.
- **Not:** Tablodaki sınıf bazlı FPR, o sınıf için bire-karşı-diğerleri FP/(FP+TN) değeridir (`metrics.py`). `BenignTraffic` satırındaki FPR, saldırıların Normal sanılma oranıdır; Normal trafiğin saldırı sanılma oranı her senaryonun özetindeki "Yanlış alarm oranı" satırındadır.

## Dengeli Normal senaryo (`balanced`) — 10 tohum

- **Makro-F1:** 0.772 ± 0.006
- **MCC:** 0.808 ± 0.003
- **Web saldırıları ortalama recall:** 0.722 ± 0.007
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 2.54 ± 0.35 %
- **Ortalama eğitim süresi:** 3.8 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.975 ± 0.004 | 0.964 ± 0.003 | 0.969 ± 0.002 | 0.997 ± 0.000 | 0.0369 ± 0.0035 |
| `Uploading_Attack` | 0.577 ± 0.027 | 0.812 ± 0.047 | 0.674 ± 0.022 | 0.717 ± 0.022 | 0.0035 ± 0.0011 |
| `Backdoor_Malware` | 0.670 ± 0.025 | 0.765 ± 0.020 | 0.714 ± 0.018 | 0.824 ± 0.016 | 0.0143 ± 0.0015 |
| `XSS` | 0.654 ± 0.019 | 0.661 ± 0.013 | 0.657 ± 0.012 | 0.800 ± 0.010 | 0.0282 ± 0.0017 |
| `SqlInjection` | 0.857 ± 0.012 | 0.805 ± 0.009 | 0.830 ± 0.009 | 0.936 ± 0.006 | 0.0244 ± 0.0013 |
| `CommandInjection` | 0.751 ± 0.010 | 0.724 ± 0.013 | 0.737 ± 0.011 | 0.875 ± 0.006 | 0.0350 ± 0.0020 |
| `BrowserHijacking` | 0.824 ± 0.011 | 0.828 ± 0.012 | 0.826 ± 0.006 | 0.932 ± 0.005 | 0.0230 ± 0.0020 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `Uploading_Attack` | `CommandInjection` | 16.3 | 306 |
| `XSS` | `CommandInjection` | 14.3 | 827 |
| `Uploading_Attack` | `XSS` | 10.7 | 202 |
| `CommandInjection` | `XSS` | 9.6 | 778 |
| `Backdoor_Malware` | `CommandInjection` | 9.2 | 445 |
| `Backdoor_Malware` | `XSS` | 9.1 | 439 |
| `Backdoor_Malware` | `SqlInjection` | 6.8 | 328 |
| `XSS` | `Backdoor_Malware` | 6.6 | 382 |

![Hata matrisi](figures/XGB_balanced_hata_matrisi.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`) — 10 tohum

- **Makro-F1:** 0.690 ± 0.009
- **MCC:** 0.779 ± 0.008
- **Web saldırıları ortalama recall:** 0.587 ± 0.012
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 0.29 ± 0.01 %
- **Ortalama eğitim süresi:** 23.6 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.997 ± 0.000 | 0.982 ± 0.001 | 0.989 ± 0.001 | 1.000 ± 0.000 | 0.1855 ± 0.0116 |
| `Uploading_Attack` | 0.321 ± 0.031 | 0.506 ± 0.025 | 0.392 ± 0.027 | 0.328 ± 0.038 | 0.0014 ± 0.0001 |
| `Backdoor_Malware` | 0.578 ± 0.024 | 0.695 ± 0.014 | 0.631 ± 0.017 | 0.695 ± 0.021 | 0.0030 ± 0.0002 |
| `XSS` | 0.529 ± 0.019 | 0.593 ± 0.014 | 0.559 ± 0.013 | 0.641 ± 0.016 | 0.0052 ± 0.0003 |
| `SqlInjection` | 0.744 ± 0.012 | 0.845 ± 0.012 | 0.792 ± 0.009 | 0.876 ± 0.009 | 0.0027 ± 0.0002 |
| `CommandInjection` | 0.651 ± 0.023 | 0.735 ± 0.018 | 0.690 ± 0.017 | 0.786 ± 0.019 | 0.0047 ± 0.0004 |
| `BrowserHijacking` | 0.697 ± 0.020 | 0.880 ± 0.009 | 0.778 ± 0.013 | 0.853 ± 0.016 | 0.0021 ± 0.0002 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `Uploading_Attack` | `XSS` | 29.1 | 548 |
| `BrowserHijacking` | `BenignTraffic` | 22.5 | 1.975 |
| `Uploading_Attack` | `BenignTraffic` | 21.9 | 411 |
| `SqlInjection` | `BenignTraffic` | 19.4 | 1.525 |
| `XSS` | `BenignTraffic` | 17.6 | 1.015 |
| `CommandInjection` | `BenignTraffic` | 15.8 | 1.286 |
| `Backdoor_Malware` | `BenignTraffic` | 14.5 | 698 |
| `XSS` | `CommandInjection` | 11.3 | 650 |

![Hata matrisi](figures/XGB_realistic_hata_matrisi.png)

