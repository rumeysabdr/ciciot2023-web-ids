# Random Forest — D0 (Ham Veri) Sonuçları

- **Betik:** `scripts/04_train_rf.py`
- **Değerlendirme kümesi:** `val` (doğrulama). Test kümesi kilitli, kullanılmadı.
- **Dengeleme:** Yok (D0). SMOTE, `class_weight="balanced"` veya hiperparametre araması yapılmadı; sabit varsayılan ayarlar:
  `n_estimators=100, n_jobs=-1`, `random_state=seed` (diğer tüm parametreler scikit-learn varsayılanları)
- **Değerler:** Tohumlar arası ortalama ± standart sapma.
- **Not:** Tablodaki sınıf bazlı FPR, o sınıf için bire-karşı-diğerleri FP/(FP+TN) değeridir (`metrics.py`). `BenignTraffic` satırındaki FPR, saldırıların Normal sanılma oranıdır; Normal trafiğin saldırı sanılma oranı her senaryonun özetindeki "Yanlış alarm oranı" satırındadır.

## Dengeli Normal senaryo (`balanced`) — 10 tohum

- **Makro-F1:** 0.761 ± 0.004
- **MCC:** 0.799 ± 0.003
- **Web saldırıları ortalama recall:** 0.701 ± 0.004
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 2.49 ± 0.19 %
- **Ortalama eğitim süresi:** 0.9 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.975 ± 0.002 | 0.953 ± 0.004 | 0.964 ± 0.002 | 0.995 ± 0.000 | 0.0477 ± 0.0038 |
| `Uploading_Attack` | 0.502 ± 0.026 | 0.877 ± 0.026 | 0.638 ± 0.021 | 0.670 ± 0.019 | 0.0018 ± 0.0005 |
| `Backdoor_Malware` | 0.644 ± 0.022 | 0.776 ± 0.013 | 0.704 ± 0.015 | 0.789 ± 0.016 | 0.0129 ± 0.0010 |
| `XSS` | 0.645 ± 0.014 | 0.650 ± 0.015 | 0.647 ± 0.008 | 0.762 ± 0.008 | 0.0291 ± 0.0023 |
| `SqlInjection` | 0.872 ± 0.013 | 0.768 ± 0.012 | 0.816 ± 0.010 | 0.919 ± 0.007 | 0.0312 ± 0.0020 |
| `CommandInjection` | 0.749 ± 0.010 | 0.723 ± 0.010 | 0.735 ± 0.007 | 0.854 ± 0.005 | 0.0351 ± 0.0018 |
| `BrowserHijacking` | 0.797 ± 0.012 | 0.849 ± 0.009 | 0.822 ± 0.007 | 0.911 ± 0.008 | 0.0190 ± 0.0014 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `Uploading_Attack` | `XSS` | 17.3 | 326 |
| `Uploading_Attack` | `CommandInjection` | 15.7 | 296 |
| `XSS` | `CommandInjection` | 13.8 | 795 |
| `Backdoor_Malware` | `CommandInjection` | 10.1 | 490 |
| `Backdoor_Malware` | `SqlInjection` | 9.2 | 443 |
| `CommandInjection` | `XSS` | 9.2 | 745 |
| `Backdoor_Malware` | `XSS` | 8.9 | 432 |
| `BrowserHijacking` | `BenignTraffic` | 8.6 | 752 |

![Hata matrisi](figures/RF_balanced_hata_matrisi.png)

## Gerçekçi Normal-Baskın senaryo (`realistic`) — 10 tohum

- **Makro-F1:** 0.754 ± 0.008
- **MCC:** 0.796 ± 0.006
- **Web saldırıları ortalama recall:** 0.622 ± 0.010
- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): 0.11 ± 0.01 %
- **Ortalama eğitim süresi:** 8.0 sn

| Sınıf | Recall | Precision | F1 | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 0.999 ± 0.000 | 0.976 ± 0.001 | 0.987 ± 0.000 | 1.000 ± 0.000 | 0.2457 ± 0.0081 |
| `Uploading_Attack` | 0.447 ± 0.028 | 0.920 ± 0.027 | 0.601 ± 0.027 | 0.611 ± 0.030 | 0.0002 ± 0.0001 |
| `Backdoor_Malware` | 0.616 ± 0.017 | 0.828 ± 0.013 | 0.706 ± 0.013 | 0.756 ± 0.013 | 0.0015 ± 0.0001 |
| `XSS` | 0.589 ± 0.015 | 0.750 ± 0.022 | 0.659 ± 0.013 | 0.724 ± 0.014 | 0.0028 ± 0.0003 |
| `SqlInjection` | 0.729 ± 0.010 | 0.864 ± 0.014 | 0.791 ± 0.009 | 0.869 ± 0.007 | 0.0022 ± 0.0003 |
| `CommandInjection` | 0.675 ± 0.020 | 0.833 ± 0.020 | 0.746 ± 0.015 | 0.808 ± 0.013 | 0.0027 ± 0.0004 |
| `BrowserHijacking` | 0.674 ± 0.018 | 0.950 ± 0.007 | 0.788 ± 0.013 | 0.856 ± 0.006 | 0.0008 ± 0.0001 |

**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):

| Gerçek sınıf | Tahmin | Satırın %'si | Adet (tüm tohumlar) |
| --- | --- | --- | --- |
| `Uploading_Attack` | `BenignTraffic` | 30.3 | 569 |
| `BrowserHijacking` | `BenignTraffic` | 28.3 | 2.485 |
| `XSS` | `BenignTraffic` | 24.8 | 1.429 |
| `SqlInjection` | `BenignTraffic` | 24.4 | 1.920 |
| `CommandInjection` | `BenignTraffic` | 21.9 | 1.778 |
| `Backdoor_Malware` | `BenignTraffic` | 20.1 | 969 |
| `Uploading_Attack` | `XSS` | 12.2 | 229 |
| `Uploading_Attack` | `CommandInjection` | 7.9 | 148 |

![Hata matrisi](figures/RF_realistic_hata_matrisi.png)

## Ekip Sözleşmesi Zorunlu Sorularının Yanıtları

### 1. Model en iyi hangi saldırıyı bildi, en çok hangisini kaçırdı?

- **En iyi bilinen saldırı:**
  - **Dengeli Normal (`balanced`):** Yakalama oranı (Recall) ve PR-AUC bakımından **`SqlInjection`** en başarılı web saldırısı sınıfı oldu (**Recall: `0.872 ± 0.013`**, **PR-AUC: `0.919 ± 0.007`**, F1: `0.816 ± 0.010`). F1 skoru açısından ise **`BrowserHijacking`** çok yakın bir farkla öne geçti (**F1: `0.822 ± 0.007`**, Recall: `0.797 ± 0.012`, Precision: `0.849 ± 0.009`, PR-AUC: `0.911 ± 0.008`).
  - **Gerçekçi Normal-Baskın (`realistic`):** Recall, F1 ve PR-AUC metriklerinin tamamında **`SqlInjection`** en iyi bilinen saldırı oldu (**Recall: `0.729 ± 0.010`**, **F1: `0.791 ± 0.009`**, **PR-AUC: `0.869 ± 0.007`**, Precision: `0.864 ± 0.014`). Onu **`BrowserHijacking`** (F1: `0.788 ± 0.013`, Recall: `0.674 ± 0.018`, Precision: `0.950 ± 0.007`) ve **`CommandInjection`** (Recall: `0.675 ± 0.020`, F1: `0.746 ± 0.015`) izledi.
- **En çok kaçırılan saldırı:**
  - Her iki senaryoda da en çok kaçırılan saldırı açık ara **`Uploading_Attack`** oldu:
    - `balanced` senaryoda Recall **`0.502 ± 0.026`** (gerçek saldırıların **%49,8'i** kaçırıldı; F1: `0.638 ± 0.021`, PR-AUC: `0.670 ± 0.019`).
    - `realistic` senaryoda Recall **`0.447 ± 0.028`** (gerçek saldırıların **%55,3'ü** kaçırıldı; F1: `0.601 ± 0.027`, PR-AUC: `0.611 ± 0.030`).
    - Buna karşılık `Uploading_Attack` precision değerinin yüksek kalması (`0.877` ve `0.920`), varsayılan Random Forest modelinin bu sınıfta yalnızca çok belirgin örneklere tahmin verip geri kalanları kaçırdığını göstermektedir.
  - `Uploading_Attack` sınıfının ardından en fazla kaçırılan sınıflar `balanced` senaryoda `Backdoor_Malware` (Recall: `0.644 ± 0.022`) ve `XSS` (Recall: `0.645 ± 0.014`), `realistic` senaryoda ise `XSS` (Recall: `0.589 ± 0.015`) ve `Backdoor_Malware` (Recall: `0.616 ± 0.017`) oldu.

### 2. Model hangi iki saldırıyı birbiriyle veya Normal trafikle karıştırdı?

- **Dengeli Normal (`balanced`) senaryo (saldırılar arası karışma baskın):**
  - En yüksek karışma **`Uploading_Attack` → `XSS`** (**%17,3**, 10 tohum toplamı 326 adet) ve **`Uploading_Attack` → `CommandInjection`** (**%15,7**, 296 adet) yönünde gerçekleşti; gerçek `Uploading_Attack` örneklerinin yaklaşık üçte biri (%33,0) bu iki sınıfa kaydı.
  - İki yönlü en belirgin saldırı çifti **`XSS` ↔ `CommandInjection`** oldu: gerçek `XSS` örneklerinin **%13,8'i** (795 adet) `CommandInjection`, gerçek `CommandInjection` örneklerinin ise **%9,2'si** (745 adet) `XSS` olarak tahmin edildi.
  - Ayrıca `Backdoor_Malware` sınıfı ağırlıklı olarak `CommandInjection` (%10,1; 490 adet), `SqlInjection` (%9,2; 443 adet) ve `XSS` (%8,9; 432 adet) ile karıştı.
  - Normal trafikle (`BenignTraffic`) en fazla karışan saldırı **`BrowserHijacking`** oldu (%8,6; 752 adet `BenignTraffic` olarak etiketlendi).
- **Gerçekçi Normal-Baskın (`realistic`) senaryo (saldırıların Normal trafikle karışması baskın):**
  - Normal trafiğin eğitim verisindeki yüksek payı nedeniyle en büyük ilk 6 hata çiftinin tamamı web saldırılarının **`BenignTraffic`** olarak tahmin edilmesi şeklinde oluştu (Benign FPR: `0.2457 ± 0.0081`):
    - `Uploading_Attack` → `BenignTraffic`: **%30,3** (569 adet)
    - `BrowserHijacking` → `BenignTraffic`: **%28,3** (2.485 adet)
    - `XSS` → `BenignTraffic`: **%24,8** (1.429 adet)
    - `SqlInjection` → `BenignTraffic`: **%24,4** (1.920 adet)
    - `CommandInjection` → `BenignTraffic`: **%21,9** (1.778 adet)
    - `Backdoor_Malware` → `BenignTraffic`: **%20,1** (969 adet)
  - Saldırıların kendi aralarındaki karışmalarda ise yine **`Uploading_Attack` → `XSS`** (**%12,2**, 229 adet) ve **`Uploading_Attack` → `CommandInjection`** (**%7,9**, 148 adet) çiftleri öne çıktı.

### 3. Veri %25'ten %100'e çıkarken puan artmaya devam etti mi, yoksa tıkandı mı?

- Ayrıntılı öğrenme eğrisi tabloları ve bootstrap %95 güven aralıkları [`RF_ogrenme_egrisi.md`](RF_ogrenme_egrisi.md) raporunda yer almaktadır. Özetle: web saldırı verisi %25'ten %100'e çıkarıldığında genel web ortalama recall `balanced` senaryoda **`0.599 → 0.701`** (+0.102), `realistic` senaryoda **`0.518 → 0.622`** (+0.104) artmaya devam etti. Sınıf bazında **`SqlInjection`** ve **`BrowserHijacking`** (her iki senaryoda) ile **`XSS`** (`realistic` senaryoda) %75→%100 aralığında güven aralıkları örtüşmeden yükselişini sürdürürken, **`Backdoor_Malware`** ve **`CommandInjection`** (ayrıca `balanced` senaryoda `XSS`) belirgin doygunluk/tıkanma işareti gösterdi. **`Uploading_Attack`** ise en büyük toplam recall artışını (+0.164 / +0.168) kaydetmesine rağmen düşük örnek sayısı nedeniyle geniş %95 güven aralığına sahip olduğundan teknik doygunluk ölçütünde örtüşme sergiledi.


