# LightGBM — Öğrenme Eğrileri (D0)

- **Betik:** `scripts/05_learning_curve_lgbm.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Model ayarları:** Varsayılan LightGBM (`n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1, n_jobs=-1, verbose=-1`, `random_state=seed`); dengeleme ve hiperparametre araması yapılmadı.
- **Yöntem:** Her web saldırısının eğitim satırlarının %25 / %50 / %75 / %100'ü kullanıldı; Benign eğitim satırları ve doğrulama kümesi sabit. Alt kümeler iç içedir.
- **Belirsizlik:** Tohumlar arası ortalama ve 1000 tekrarlı bootstrap %95 güven aralığı (GA).
- **Doygunluk işareti:** %75 ile %100 arasında recall GA'ları örtüşüyorsa "evet" (Öneri, Bölüm 2.8). Bu betimleyici bir işarettir; tek başına neden göstermez.
- **Not:** Sonuçlar ortak `results/LGBM_metrics.csv` dosyasına değil, ayrı `results/learning_curve/` dosyalarına yazıldı; ortak CSV şemasında veri oranı sütunu yok. Ekip ortak bir öğrenme eğrisi şemasına karar verirse bu dosyalar kolayca dönüştürülebilir.

## Dengeli Normal senaryo (`balanced`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.521 [0.498–0.542] | 0.556 [0.536–0.574] | 0.569 [0.552–0.584] | 0.569 [0.551–0.589] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.598 [0.579–0.618] | 0.635 [0.615–0.654] | 0.644 [0.629–0.657] | 0.664 [0.651–0.677] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.599 [0.584–0.617] | 0.623 [0.607–0.642] | 0.631 [0.620–0.644] | 0.646 [0.635–0.657] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.775 [0.766–0.785] | 0.822 [0.816–0.829] | 0.847 [0.839–0.855] | 0.859 [0.853–0.865] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.689 [0.677–0.700] | 0.729 [0.724–0.734] | 0.743 [0.737–0.748] | 0.756 [0.746–0.765] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.710 [0.701–0.719] | 0.773 [0.763–0.784] | 0.803 [0.794–0.811] | 0.823 [0.818–0.828] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.637 | 0.672 | +0.048 | +0.001 | evet |
| `Backdoor_Malware` | 0.660 | 0.714 | +0.066 | +0.020 | evet |
| `XSS` | 0.633 | 0.653 | +0.046 | +0.015 | evet |
| `SqlInjection` | 0.805 | 0.833 | +0.085 | +0.012 | evet |
| `CommandInjection` | 0.714 | 0.735 | +0.067 | +0.014 | evet |
| `BrowserHijacking` | 0.779 | 0.826 | +0.113 | +0.021 | hayır |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.737 | 0.649 | %0.89 |
| 50 | 0.757 | 0.690 | %1.59 |
| 75 | 0.764 | 0.706 | %2.09 |
| 100 | 0.772 | 0.720 | %2.51 |

![Öğrenme eğrileri](figures/LGBM_ogrenme_egrisi_balanced.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.173 [0.156–0.190] | 0.266 [0.248–0.285] | 0.287 [0.233–0.324] | 0.355 [0.331–0.381] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.308 [0.295–0.322] | 0.399 [0.387–0.412] | 0.474 [0.395–0.531] | 0.539 [0.531–0.548] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.323 [0.310–0.336] | 0.376 [0.362–0.387] | 0.431 [0.346–0.491] | 0.501 [0.486–0.516] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.545 [0.528–0.562] | 0.656 [0.649–0.663] | 0.704 [0.694–0.713] | 0.722 [0.715–0.729] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.280 [0.250–0.311] | 0.487 [0.465–0.505] | 0.527 [0.469–0.572] | 0.581 [0.568–0.592] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.335 [0.317–0.354] | 0.483 [0.466–0.500] | 0.538 [0.457–0.599] | 0.583 [0.560–0.605] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.150 | 0.361 | +0.182 | +0.069 | hayır |
| `Backdoor_Malware` | 0.322 | 0.572 | +0.230 | +0.064 | evet |
| `XSS` | 0.360 | 0.530 | +0.178 | +0.070 | evet |
| `SqlInjection` | 0.637 | 0.768 | +0.178 | +0.019 | hayır |
| `CommandInjection` | 0.328 | 0.616 | +0.301 | +0.054 | evet |
| `BrowserHijacking` | 0.415 | 0.679 | +0.248 | +0.045 | evet |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.455 | 0.327 | %1.47 |
| 50 | 0.565 | 0.445 | %0.73 |
| 75 | 0.607 | 0.494 | %0.77 |
| 100 | 0.644 | 0.547 | %0.93 |

![Öğrenme eğrileri](figures/LGBM_ogrenme_egrisi_realistic.png)

