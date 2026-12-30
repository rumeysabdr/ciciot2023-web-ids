# D0 (Ham Veri) — Doğrulama (Val) vs Test Değerlendirme Özeti

- **Betik:** `scripts/06_eval_d0_test.py`
- **Deney protokolü:** RF, XGBoost ve LightGBM modelleri mevcut `04_train_*.py` betiklerindeki birebir aynı varsayılan D0 hiperparametreleriyle her tohumda (0–9) ve her iki senaryoda (`balanced`, `realistic`) **yalnızca `train`** kümesiyle eğitildi; ardından hem `val` hem kilitli `test` kümesinde değerlendirildi (`test` verisi eğitime asla girmedi).
- **Bölme dosyası:** `data/processed/splits_10seeds.json` (10 tohum, %70 eğitim / %15 doğrulama / %15 test).
- **Varsayılan D0 hiperparametreleri:**
  - **Random Forest:** `n_estimators=100, n_jobs=-1, random_state=seed`
  - **XGBoost:** `n_estimators=100, max_depth=6, learning_rate=0.3, tree_method=hist, eval_metric=mlogloss, n_jobs=-1, random_state=seed`
  - **LightGBM:** `n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1, n_jobs=-1, verbose=-1, random_state=seed`
- **Değer gösterimi:** 10 tohum arası `ortalama ± standart sapma`; `Δ = Test − Val` ortalama farkıdır.

## 1. Doğrulama Kümesi Tutarlılık Kontrolü (Sanity Check)

Bu çalışmada yeniden eğitilen modellerin `val` sonuçları, mevcut `results/RF_genel_metrikler.csv`, `results/XGB_genel_metrikler.csv`, `results/LGBM_genel_metrikler.csv` ve `results/*_metrics.csv` dosyalarıyla tohum bazında karşılaştırıldı:

| Model | Senaryo | Mutlak Δ Ort. Makro-F1 | Mutlak Δ Ort. MCC | Mutlak Δ Ort. Web Recall | Mutlak Δ Ort. Yanlış Alarm | Tohum Maks Mutlak Δ | Durum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | Dengeli Normal | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Birebir eşleşti |
| Random Forest | Gerçekçi Normal-Baskın | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Birebir eşleşti |
| XGBoost | Dengeli Normal | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Birebir eşleşti |
| XGBoost | Gerçekçi Normal-Baskın | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Birebir eşleşti |
| LightGBM | Dengeli Normal | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | Birebir eşleşti |
| LightGBM | Gerçekçi Normal-Baskın | 0.000307 | 0.004220 | 0.002671 | 0.000368 | 0.044106 | Ortalamada tutarlı (OpenMP*) |

*Not:* Random Forest (`balanced`, `realistic`), XGBoost (`balanced`, `realistic`) ve LightGBM (`balanced`) sonuçları tohum bazında `0.000000` farkla birebir eşleşmektedir. LightGBM `realistic` senaryosunda ise `LGBM_PARAMS` varsayılan olarak `n_jobs=-1` (çok iş parçacıklı OpenMP, `deterministic=False`) kullandığından iş parçacığı zamanlamasına bağlı küçük bölme farkları oluşabilmekte, ancak 10 tohumluk ortalamalar mevcut `results/LGBM_genel_metrikler.csv` sonuçlarıyla 1 standart sapma içinde tutarlı kalmaktadır.

## 2. Genel Metrikler: Doğrulama (`val`) vs Test (`test`)

### Dengeli Normal senaryo (`balanced`) — 10 tohum

| Model | Makro-F1 (Val) | Makro-F1 (Test) | Δ Makro-F1 | MCC (Val) | MCC (Test) | Δ MCC | Web Ort. Recall (Val) | Web Ort. Recall (Test) | Δ Web Recall | Yanlış Alarm % (Val) | Yanlış Alarm % (Test) | Δ Yanlış Alarm (puan) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** | 0.761 ± 0.004 | 0.762 ± 0.006 | +0.0009 | 0.799 ± 0.003 | 0.799 ± 0.006 | +0.0000 | 0.701 ± 0.004 | 0.701 ± 0.007 | +0.0001 | 2.49 ± 0.19 | 2.58 ± 0.20 | +0.091 |
| **XGBoost** | 0.772 ± 0.006 | 0.773 ± 0.005 | +0.0005 | 0.808 ± 0.003 | 0.809 ± 0.005 | +0.0011 | 0.722 ± 0.007 | 0.722 ± 0.007 | -0.0003 | 2.54 ± 0.35 | 2.59 ± 0.26 | +0.051 |
| **LightGBM** | 0.772 ± 0.008 | 0.768 ± 0.005 | -0.0038 | 0.807 ± 0.005 | 0.805 ± 0.005 | -0.0020 | 0.720 ± 0.009 | 0.714 ± 0.007 | -0.0053 | 2.51 ± 0.24 | 2.46 ± 0.25 | -0.051 |

### Gerçekçi Normal-Baskın senaryo (`realistic`) — 10 tohum

| Model | Makro-F1 (Val) | Makro-F1 (Test) | Δ Makro-F1 | MCC (Val) | MCC (Test) | Δ MCC | Web Ort. Recall (Val) | Web Ort. Recall (Test) | Δ Web Recall | Yanlış Alarm % (Val) | Yanlış Alarm % (Test) | Δ Yanlış Alarm (puan) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** | 0.754 ± 0.008 | 0.758 ± 0.005 | +0.0038 | 0.796 ± 0.006 | 0.797 ± 0.004 | +0.0010 | 0.622 ± 0.010 | 0.625 ± 0.007 | +0.0037 | 0.11 ± 0.01 | 0.10 ± 0.02 | -0.006 |
| **XGBoost** | 0.690 ± 0.009 | 0.693 ± 0.006 | +0.0034 | 0.779 ± 0.008 | 0.780 ± 0.004 | +0.0015 | 0.587 ± 0.012 | 0.589 ± 0.007 | +0.0029 | 0.29 ± 0.01 | 0.28 ± 0.02 | -0.009 |
| **LightGBM** | 0.646 ± 0.017 | 0.643 ± 0.012 | -0.0031 | 0.711 ± 0.019 | 0.709 ± 0.018 | -0.0018 | 0.547 ± 0.012 | 0.543 ± 0.007 | -0.0045 | 0.96 ± 0.31 | 0.96 ± 0.34 | -0.002 |

![D0 Val vs Test Genel Metrikler](figures/D0_val_vs_test_genel.png)

## 3. Altı Web Saldırısı için Sınıf Bazlı Recall Karşılaştırması (`val` vs `test`)

### Gerçekçi Normal-Baskın senaryo (`realistic`) — 10 tohum

| Web Saldırısı | RF Val | RF Test | RF Δ | XGB Val | XGB Test | XGB Δ | LGBM Val | LGBM Test | LGBM Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.447 ± 0.028 | 0.463 ± 0.038 | +0.015 | 0.321 ± 0.031 | 0.323 ± 0.033 | +0.002 | 0.352 ± 0.038 | 0.337 ± 0.035 | -0.015 |
| `Backdoor_Malware` | 0.616 ± 0.017 | 0.626 ± 0.021 | +0.010 | 0.578 ± 0.024 | 0.595 ± 0.021 | +0.017 | 0.540 ± 0.013 | 0.547 ± 0.017 | +0.007 |
| `XSS` | 0.589 ± 0.015 | 0.591 ± 0.024 | +0.002 | 0.529 ± 0.019 | 0.524 ± 0.017 | -0.005 | 0.501 ± 0.027 | 0.486 ± 0.021 | -0.015 |
| `SqlInjection` | 0.729 ± 0.010 | 0.727 ± 0.014 | -0.001 | 0.744 ± 0.012 | 0.745 ± 0.015 | +0.000 | 0.724 ± 0.013 | 0.718 ± 0.017 | -0.006 |
| `CommandInjection` | 0.675 ± 0.020 | 0.677 ± 0.014 | +0.001 | 0.651 ± 0.023 | 0.660 ± 0.013 | +0.009 | 0.582 ± 0.031 | 0.585 ± 0.042 | +0.002 |
| `BrowserHijacking` | 0.674 ± 0.018 | 0.669 ± 0.013 | -0.005 | 0.697 ± 0.020 | 0.690 ± 0.018 | -0.007 | 0.584 ± 0.033 | 0.583 ± 0.029 | -0.000 |

### Dengeli Normal senaryo (`balanced`) — 10 tohum

| Web Saldırısı | RF Val | RF Test | RF Δ | XGB Val | XGB Test | XGB Δ | LGBM Val | LGBM Test | LGBM Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.502 ± 0.026 | 0.501 ± 0.021 | -0.002 | 0.577 ± 0.027 | 0.568 ± 0.029 | -0.009 | 0.569 ± 0.035 | 0.558 ± 0.027 | -0.011 |
| `Backdoor_Malware` | 0.644 ± 0.022 | 0.647 ± 0.023 | +0.003 | 0.670 ± 0.025 | 0.665 ± 0.023 | -0.005 | 0.664 ± 0.023 | 0.655 ± 0.023 | -0.009 |
| `XSS` | 0.645 ± 0.014 | 0.635 ± 0.016 | -0.010 | 0.654 ± 0.019 | 0.651 ± 0.016 | -0.003 | 0.646 ± 0.020 | 0.633 ± 0.015 | -0.013 |
| `SqlInjection` | 0.872 ± 0.013 | 0.870 ± 0.011 | -0.002 | 0.857 ± 0.012 | 0.854 ± 0.015 | -0.003 | 0.859 ± 0.010 | 0.856 ± 0.012 | -0.003 |
| `CommandInjection` | 0.749 ± 0.010 | 0.753 ± 0.014 | +0.004 | 0.751 ± 0.010 | 0.760 ± 0.017 | +0.009 | 0.756 ± 0.017 | 0.759 ± 0.016 | +0.003 |
| `BrowserHijacking` | 0.797 ± 0.012 | 0.803 ± 0.018 | +0.006 | 0.824 ± 0.011 | 0.832 ± 0.017 | +0.009 | 0.823 ± 0.009 | 0.825 ± 0.015 | +0.002 |

![D0 Gerçekçi Senaryo Sınıf Bazlı Recall](figures/D0_val_vs_test_sinif_bazli.png)

## 4. Gerçekçi Senaryoda Test Hata Matrisleri (`seed=0`)

Aşağıdaki üç panelde, gerçekçi normal-baskın senaryoda `seed=0` test kümesi için Random Forest, XGBoost ve LightGBM modellerinin hata matrisleri yan yana sunulmaktadır:

![D0 Test Hata Matrisleri](figures/D0_test_hata_matrisleri.png)

## 5. Özet Bulgular

- **Dengeli Normal (`balanced`):** Tüm modellerde `val` ve `test` Makro-F1 ortalamaları arasındaki en büyük mutlak fark **`0.0038`** düzeyindedir. Test kümesinde en yüksek ortalama Makro-F1 değerine **XGBoost** (`0.773`) ulaşmıştır.
- **Gerçekçi Normal-Baskın (`realistic`):** Tüm modellerde `val` ve `test` Makro-F1 ortalamaları arasındaki en büyük mutlak fark **`0.0038`** düzeyindedir. Test kümesinde en yüksek ortalama Makro-F1 değerine **Random Forest** (`0.758`) ulaşmıştır.
- **Gerçekçi senaryo `seed=0` test kümesinde `BenignTraffic` olarak kaçırılan web saldırısı oranı:** Random Forest: 923/3.724 (%24.8), XGBoost: 683/3.724 (%18.3), LightGBM: 889/3.724 (%23.9).

## 6. Üretilen Dosyalar

- `results/RF_metrics_test.csv`
- `results/XGB_metrics_test.csv`
- `results/LGBM_metrics_test.csv`
- `results/D0_test_genel_metrikler.csv`
- `reports/D0_val_vs_test_ozet.md`
- `reports/figures/D0_val_vs_test_genel.png`
- `reports/figures/D0_val_vs_test_sinif_bazli.png`
- `reports/figures/D0_test_hata_matrisleri.png`

