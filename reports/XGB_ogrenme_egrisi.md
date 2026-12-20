# XGBoost — Öğrenme Eğrileri (D0)

- **Betik:** `scripts/05_learning_curve_xgb.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Yöntem:** Her web saldırısının eğitim satırlarının %25 / %50 / %75 / %100'ü kullanıldı; Benign eğitim satırları ve doğrulama kümesi sabit. Alt kümeler iç içedir.
- **Belirsizlik:** Tohumlar arası ortalama ve 1000 tekrarlı bootstrap %95 güven aralığı (GA).
- **Doygunluk işareti:** %75 ile %100 arasında recall GA'ları örtüşüyorsa "evet" (Öneri, Bölüm 2.8). Bu betimleyici bir işarettir; tek başına neden göstermez.
- **Not:** Sonuçlar ortak `results/XGB_metrics.csv` dosyasına değil, ayrı `results/learning_curve/` dosyalarına yazıldı; ortak CSV şemasında veri oranı sütunu yok. Ekip ortak bir öğrenme eğrisi şemasına karar verirse bu dosyalar kolayca dönüştürülebilir.

## Dengeli Normal senaryo (`balanced`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.552 [0.535–0.566] | 0.564 [0.545–0.580] | 0.576 [0.553–0.597] | 0.577 [0.562–0.593] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.602 [0.578–0.631] | 0.637 [0.614–0.659] | 0.652 [0.636–0.666] | 0.670 [0.656–0.684] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.627 [0.612–0.645] | 0.638 [0.624–0.652] | 0.647 [0.637–0.658] | 0.654 [0.643–0.666] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.779 [0.771–0.790] | 0.819 [0.813–0.827] | 0.842 [0.836–0.849] | 0.857 [0.850–0.864] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.701 [0.691–0.712] | 0.733 [0.723–0.741] | 0.753 [0.746–0.762] | 0.751 [0.746–0.757] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.717 [0.708–0.728] | 0.779 [0.770–0.788] | 0.807 [0.799–0.814] | 0.824 [0.817–0.830] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.666 | 0.674 | +0.026 | +0.001 | evet |
| `Backdoor_Malware` | 0.669 | 0.714 | +0.068 | +0.018 | evet |
| `XSS` | 0.657 | 0.657 | +0.027 | +0.007 | evet |
| `SqlInjection` | 0.806 | 0.830 | +0.077 | +0.014 | hayır |
| `CommandInjection` | 0.724 | 0.737 | +0.050 | -0.002 | evet |
| `BrowserHijacking` | 0.785 | 0.826 | +0.106 | +0.017 | hayır |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.748 | 0.663 | %0.95 |
| 50 | 0.761 | 0.695 | %1.60 |
| 75 | 0.769 | 0.713 | %2.12 |
| 100 | 0.772 | 0.722 | %2.54 |

![Öğrenme eğrileri](figures/XGB_ogrenme_egrisi_balanced.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.137 [0.122–0.154] | 0.204 [0.155–0.248] | 0.277 [0.213–0.319] | 0.321 [0.303–0.339] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.367 [0.355–0.381] | 0.467 [0.446–0.490] | 0.548 [0.531–0.563] | 0.578 [0.564–0.592] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.363 [0.341–0.381] | 0.452 [0.428–0.473] | 0.509 [0.498–0.521] | 0.529 [0.518–0.540] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.626 [0.604–0.645] | 0.686 [0.669–0.700] | 0.731 [0.724–0.739] | 0.744 [0.738–0.752] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.414 [0.402–0.429] | 0.587 [0.568–0.607] | 0.630 [0.614–0.648] | 0.651 [0.637–0.664] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.525 [0.517–0.533] | 0.629 [0.614–0.643] | 0.670 [0.656–0.683] | 0.697 [0.685–0.709] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.180 | 0.392 | +0.184 | +0.044 | evet |
| `Backdoor_Malware` | 0.419 | 0.631 | +0.210 | +0.030 | hayır |
| `XSS` | 0.417 | 0.559 | +0.166 | +0.019 | evet |
| `SqlInjection` | 0.727 | 0.792 | +0.119 | +0.013 | evet |
| `CommandInjection` | 0.458 | 0.690 | +0.237 | +0.021 | evet |
| `BrowserHijacking` | 0.642 | 0.778 | +0.172 | +0.027 | hayır |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.547 | 0.405 | %0.13 |
| 50 | 0.629 | 0.504 | %0.18 |
| 75 | 0.672 | 0.561 | %0.24 |
| 100 | 0.690 | 0.587 | %0.29 |

![Öğrenme eğrileri](figures/XGB_ogrenme_egrisi_realistic.png)

