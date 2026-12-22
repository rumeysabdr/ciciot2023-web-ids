# Random Forest — Öğrenme Eğrileri (D0)

- **Betik:** `scripts/05_learning_curve_rf.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Model ayarları:** Varsayılan Random Forest (`n_estimators=100, n_jobs=-1, random_state=seed`); dengeleme (SMOTE / `class_weight`) ve hiperparametre araması yapılmadı.
- **Yöntem:** Her web saldırısının eğitim satırlarının %25 / %50 / %75 / %100'ü kullanıldı; Benign eğitim satırları ve doğrulama kümesi sabit. Alt kümeler iç içedir.
- **Belirsizlik:** Tohumlar arası ortalama ve 1000 tekrarlı bootstrap %95 güven aralığı (GA).
- **Doygunluk işareti:** %75 ile %100 arasında recall GA'ları örtüşüyorsa "evet" (Öneri, Bölüm 2.8). Bu betimleyici bir işarettir; tek başına neden göstermez.
- **Not:** Sonuçlar ortak `results/RF_metrics.csv` dosyasına değil, ayrı `results/learning_curve/` dosyalarına yazıldı; ortak CSV şemasında veri oranı sütunu yok. Ekip ortak bir öğrenme eğrisi şemasına karar verirse bu dosyalar kolayca dönüştürülebilir.

## Dengeli Normal senaryo (`balanced`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.338 [0.316–0.357] | 0.426 [0.411–0.441] | 0.476 [0.458–0.494] | 0.502 [0.487–0.516] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.578 [0.561–0.593] | 0.618 [0.602–0.634] | 0.640 [0.626–0.651] | 0.644 [0.630–0.657] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.593 [0.581–0.606] | 0.627 [0.613–0.643] | 0.639 [0.628–0.649] | 0.645 [0.637–0.653] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.749 [0.741–0.758] | 0.818 [0.813–0.823] | 0.853 [0.846–0.860] | 0.872 [0.863–0.878] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.671 [0.661–0.681] | 0.718 [0.710–0.726] | 0.739 [0.735–0.744] | 0.749 [0.743–0.754] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.663 [0.655–0.671] | 0.729 [0.720–0.738] | 0.769 [0.763–0.776] | 0.797 [0.790–0.803] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.482 | 0.638 | +0.164 | +0.027 | evet |
| `Backdoor_Malware` | 0.667 | 0.704 | +0.066 | +0.004 | evet |
| `XSS` | 0.632 | 0.647 | +0.051 | +0.005 | evet |
| `SqlInjection` | 0.785 | 0.816 | +0.123 | +0.018 | hayır |
| `CommandInjection` | 0.719 | 0.735 | +0.077 | +0.009 | evet |
| `BrowserHijacking` | 0.770 | 0.822 | +0.134 | +0.028 | hayır |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.709 | 0.599 | %0.49 |
| 50 | 0.740 | 0.656 | %1.28 |
| 75 | 0.755 | 0.686 | %1.89 |
| 100 | 0.761 | 0.701 | %2.49 |

![Öğrenme eğrileri](figures/RF_ogrenme_egrisi_balanced.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`)

**Recall (ortalama [%95 GA])**

| Sınıf | Eğitim satırı (%25 / %50 / %75 / %100) | Recall %25 | Recall %50 | Recall %75 | Recall %100 |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 219 / 438 / 657 / 876 | 0.280 [0.254–0.304] | 0.360 [0.342–0.380] | 0.411 [0.387–0.437] | 0.447 [0.431–0.463] |
| `Backdoor_Malware` | 563 / 1.126 / 1.690 / 2.253 | 0.534 [0.521–0.547] | 0.577 [0.567–0.587] | 0.604 [0.591–0.616] | 0.616 [0.606–0.625] |
| `XSS` | 673 / 1.346 / 2.019 / 2.692 | 0.518 [0.506–0.529] | 0.551 [0.539–0.562] | 0.566 [0.554–0.576] | 0.589 [0.580–0.597] |
| `SqlInjection` | 918 / 1.836 / 2.754 / 3.672 | 0.612 [0.599–0.625] | 0.678 [0.670–0.686] | 0.711 [0.703–0.718] | 0.729 [0.723–0.735] |
| `CommandInjection` | 946 / 1.893 / 2.840 / 3.786 | 0.602 [0.590–0.615] | 0.637 [0.625–0.649] | 0.659 [0.646–0.673] | 0.675 [0.663–0.687] |
| `BrowserHijacking` | 1.025 / 2.050 / 3.076 / 4.101 | 0.565 [0.553–0.577] | 0.614 [0.604–0.624] | 0.647 [0.637–0.658] | 0.674 [0.662–0.684] |

**Özet: F1 ve recall değişimi**

| Sınıf | F1 %25 | F1 %100 | Recall artışı %25→%100 | Recall artışı %75→%100 | Doygunluk işareti |
| --- | --- | --- | --- | --- | --- |
| `Uploading_Attack` | 0.431 | 0.601 | +0.168 | +0.037 | evet |
| `Backdoor_Malware` | 0.656 | 0.706 | +0.082 | +0.013 | evet |
| `XSS` | 0.630 | 0.659 | +0.071 | +0.023 | hayır |
| `SqlInjection` | 0.734 | 0.791 | +0.117 | +0.018 | hayır |
| `CommandInjection` | 0.717 | 0.746 | +0.073 | +0.017 | evet |
| `BrowserHijacking` | 0.718 | 0.788 | +0.109 | +0.027 | hayır |

**Genel metrikler (tohum ortalaması)**

| Veri oranı (%) | Makro-F1 | Web ort. recall | Yanlış alarm oranı |
| --- | --- | --- | --- |
| 25 | 0.695 | 0.518 | %0.01 |
| 50 | 0.728 | 0.569 | %0.03 |
| 75 | 0.744 | 0.600 | %0.07 |
| 100 | 0.754 | 0.622 | %0.11 |

![Öğrenme eğrileri](figures/RF_ogrenme_egrisi_realistic.png)

## Ekip Sözleşmesi Zorunlu Sorusunun Yanıtı

### Veri %25'ten %100'e çıkarken puan artmaya devam etti mi, yoksa tıkandı mı?

- **Genel eğilim (artış devam etti):** Her iki senaryoda da eğitimdeki web saldırı verisi %25'ten %100'e çıktıkça modelin genel performansı kesintisiz biçimde yükseldi:
  - **Dengeli Normal (`balanced`):** Web ortalama recall **`0.599 → 0.656 → 0.686 → 0.701`** (+0.102), Makro-F1 **`0.709 → 0.740 → 0.755 → 0.761`** (+0.052) arttı. Buna paralel olarak yanlış alarm oranı `%0.49`'dan `%2.49`'a yükseldi.
  - **Gerçekçi Normal-Baskın (`realistic`):** Web ortalama recall **`0.518 → 0.569 → 0.600 → 0.622`** (+0.104), Makro-F1 **`0.695 → 0.728 → 0.744 → 0.754`** (+0.059) arttı; yanlış alarm oranı ise `%0.01`'den yalnızca `%0.11`'e çıktı.
- **Artmaya devam eden sınıflar (%75 → %100 arasında doygunluk işareti = `hayır`):**
  - **`SqlInjection`:** Her iki senaryoda da %75 ile %100 recall %95 GA'ları ayrık kalarak yükselmeye devam etti (`balanced`: `0.749 → 0.872`, son adım `+0.018`; `realistic`: `0.612 → 0.729`, son adım `+0.018`).
  - **`BrowserHijacking`:** Her iki senaryoda da güçlü ve istatistiksel olarak ayrışan artış sürdü (`balanced`: `0.663 → 0.797`, son adım `+0.028`; `realistic`: `0.565 → 0.674`, son adım `+0.027`).
  - **`XSS` (`realistic` senaryo):** Gerçekçi senaryoda %75'ten %100'e `+0.023` artışla (`[0.554–0.576]` → `[0.580–0.597]`) artmaya devam etti.
- **Tıkanma / doygunluk işareti gösteren sınıflar (%75 → %100 arasında doygunluk işareti = `evet`):**
  - **`Backdoor_Malware`:** Özellikle `balanced` senaryoda %75'ten %100'e yalnızca `+0.004` (`0.640 → 0.644`), `realistic` senaryoda `+0.013` (`0.604 → 0.616`) değişimle belirgin plato/tıkanma gösterdi.
  - **`CommandInjection`:** Son adımda artış yavaşladı (`balanced`: `+0.009`, `realistic`: `+0.017`) ve %75–%100 güven aralıkları örtüştü.
  - **`XSS` (`balanced` senaryo):** Dengeli senaryoda %75→%100 artışı `+0.005` (`0.639 → 0.645`) ile yataylaştı.
- **Özel durum — `Uploading_Attack`:**
  - `Uploading_Attack`, %25'ten %100'e **tüm sınıflar içinde en yüksek toplam recall artışını** gösterdi (`balanced`: `0.338 → 0.502`, **`+0.164`**; `realistic`: `0.280 → 0.447`, **`+0.168`**; son %75→%100 adımında da sırasıyla `+0.027` ve `+0.037`).
  - Teknik doygunluk ölçütünün `evet` çıkmasının nedeni eğrinin düzleşmesi değil, eğitimde yalnızca 876 örneğe sahip olması yüzünden tohumlar arası varyansın ve bootstrap %95 GA'sının geniş kalmasıdır (`balanced` %75 `[0.458–0.494]` vs %100 `[0.487–0.516]`; `realistic` %75 `[0.387–0.437]` vs %100 `[0.431–0.463]`). Dolayısıyla bu sınıf veri artışından hâlâ belirgin biçimde yararlanmaktadır.

> Not: Ekip sözleşmesinin ilk iki sorusunun (en iyi bilinen / en çok kaçırılan saldırılar ve en çok karışan sınıf çiftleri) ayrıntılı yanıtları [`RF_D0_sonuclar.md`](RF_D0_sonuclar.md) raporundadır.


