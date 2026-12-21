# Veri Envanteri ve Bölme Raporu

- **Üretim tarihi:** 2026-12-21 01:29
- **Üreten betik:** `scripts/03_split_verify.py`
- **Girdi:** `data/processed/clean_all.parquet`
- **Girdi SHA-256:** `ad889aecaa85efc990eceb6d4b8f6345435e73002c6faac125f03094f5cb4bdd`
- **Satır × sütun:** 1.123.024 × 40 (39 öznitelik + `label`)
- **Bölme tohumları:** 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (referans tohum: 0)
- **Benign örnekleme tohumu:** 42

## 1. Veri temizliği (02_clean.py)

| step | rows | cols | removed_rows | note |
| --- | --- | --- | --- | --- |
| 0_raw_loaded | 1.123.024 | 47 | 0 | Ham veri yüklendi |
| 1_drop_nan_inf | 1.123.024 | 47 | 0 | NaN ve Inf satırları silindi |
| 2_drop_duplicates | 1.123.024 | 47 | 0 | Birebir kopya satırlar silindi |
| 3_drop_conflicts | 1.123.024 | 47 | 0 | Özellikleri aynı etiketi farklı satırlar silindi |
| 4_drop_constant_cols | 1.123.024 | 40 | 0 | Silinen 7 sabit sütun: Drate, ece_flag_number, Telnet, SMTP, SSH, IRC, DHCP |

Bu betik girdi dosyasını yeniden denetledi: aynı öznitelik vektörüne sahip satır sayısı **0** (bölme ve sızıntı testi için ön koşul).

## 2. Öznitelikler ve etiketler

39 sayısal öznitelik: `flow_duration`, `Header_Length`, `Protocol Type`, `Duration`, `Rate`, `Srate`, `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `cwr_flag_number`, `ack_count`, `syn_count`, `fin_count`, `urg_count`, `rst_count`, `HTTP`, `HTTPS`, `DNS`, `TCP`, `UDP`, `ARP`, `ICMP`, `IPv`, `LLC`, `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `IAT`, `Number`, `Magnitue`, `Radius`, `Covariance`, `Variance`, `Weight`

| Etiket ID | Sınıf | clean_all satır sayısı |
| --- | --- | --- |
| 0 | `BenignTraffic` | 1.098.195 |
| 1 | `Uploading_Attack` | 1.252 |
| 2 | `Backdoor_Malware` | 3.218 |
| 3 | `XSS` | 3.846 |
| 4 | `SqlInjection` | 5.245 |
| 5 | `CommandInjection` | 5.409 |
| 6 | `BrowserHijacking` | 5.859 |

## 3. Normal trafik senaryoları

- **Dengeli Normal (`balanced`):** Benign = web saldırıları toplamı × 1 = 24.829
- **Gerçekçi Normal-Baskın (`realistic`):** Benign = web saldırıları toplamı × 10 = 248.290
- Web saldırılarının tamamı (24.829 satır) iki senaryoda da yer alır. Benign satırları tek bir sabit karıştırmadan (tohum 42) sırayla alındığı için dengeli senaryonun Benign satırları, gerçekçi senaryonunkilerin alt kümesidir.

| Sınıf | Dengeli Normal | Gerçekçi Normal-Baskın |
| --- | --- | --- |
| `BenignTraffic` | 24.829 | 248.290 |
| `Uploading_Attack` | 1.252 | 1.252 |
| `Backdoor_Malware` | 3.218 | 3.218 |
| `XSS` | 3.846 | 3.846 |
| `SqlInjection` | 5.245 | 5.245 |
| `CommandInjection` | 5.409 | 5.409 |
| `BrowserHijacking` | 5.859 | 5.859 |
| **Toplam** | 49.658 | 273.119 |

![Senaryolara göre sınıf dağılımı](figures/sinif_dagilimi.png)

## 4. Katmanlı %70 / %15 / %15 bölme

Bölme indeksleri `data/processed/splits_10seeds.json` dosyasındadır. Yapı: `splits[senaryo][seed]["train" | "val" | "test"]`. İndeksler senaryo parquet dosyasındaki satır sırasını (`iloc`) gösterir.

> **Kural:** `test` kümesi kilitlidir. Faz 1–3 boyunca tüm sonuçlar `val` kümesinde raporlanır; `test` yalnızca nihai değerlendirmede bir kez kullanılır.

### Dengeli Normal (`balanced`)

| Sınıf | Eğitim (tohum 0) | Doğrulama (tohum 0) | Test (tohum 0) | Doğrulama min–maks (10 tohum) | Test min–maks (10 tohum) |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 17.380 | 3.724 | 3.725 | 3.724–3.725 | 3.724–3.725 |
| `Uploading_Attack` | 876 | 188 | 188 | 188 | 188 |
| `Backdoor_Malware` | 2.253 | 483 | 482 | 483 | 482 |
| `XSS` | 2.692 | 577 | 577 | 577 | 577 |
| `SqlInjection` | 3.672 | 786 | 787 | 786–787 | 786–787 |
| `CommandInjection` | 3.786 | 812 | 811 | 811–812 | 811–812 |
| `BrowserHijacking` | 4.101 | 879 | 879 | 879 | 879 |

### Gerçekçi Normal-Baskın (`realistic`)

| Sınıf | Eğitim (tohum 0) | Doğrulama (tohum 0) | Test (tohum 0) | Doğrulama min–maks (10 tohum) | Test min–maks (10 tohum) |
| --- | --- | --- | --- | --- | --- |
| `BenignTraffic` | 173.803 | 37.243 | 37.244 | 37.243–37.244 | 37.243–37.244 |
| `Uploading_Attack` | 876 | 188 | 188 | 188 | 188 |
| `Backdoor_Malware` | 2.253 | 482 | 483 | 482–483 | 482–483 |
| `XSS` | 2.692 | 577 | 577 | 577 | 577 |
| `SqlInjection` | 3.672 | 787 | 786 | 786–787 | 786–787 |
| `CommandInjection` | 3.786 | 812 | 811 | 811–812 | 811–812 |
| `BrowserHijacking` | 4.101 | 879 | 879 | 879 | 879 |

## 5. Otomatik sızıntı testi

Sonuç: ✅ **GEÇTİ** — 20/20 bölmede eğitim, doğrulama ve test kümeleri arasında ne ortak satır indeksi ne de aynı öznitelik vektörü (64 bit satır özeti) var; üç küme birlikte senaryonun tamamını kapsıyor.

| Senaryo | Tohum | Eğitim | Doğrulama | Test | İndeks kesişimi | Kapsam tam | Özet ∩ eğitim–doğr. | Özet ∩ eğitim–test | Özet ∩ doğr.–test | Geçti |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | 0 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 1 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 2 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 3 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 4 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 5 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 6 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 7 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 8 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| balanced | 9 | 34.760 | 7.449 | 7.449 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 0 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 1 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 2 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 3 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 4 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 5 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 6 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 7 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 8 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |
| realistic | 9 | 191.183 | 40.968 | 40.968 | 0 | evet | 0 | 0 | 0 | evet |

## 6. Veriyle ilgili gözlemler

- **Birebir aynı sütun çiftleri:** `Rate` = `Srate`, `IPv` = `LLC`. Ağaç modellerini bozmaz, ancak TreeSHAP önemi bu çiftler arasında bölünebilir.
- **IAT dağılımı:** Aşağıdaki tabloda sınıf bazında çeyreklikler var. Çok büyük IAT değerleri sınıf bazında dar bantlarda toplanıyorsa bu, ölçüm zamanına bağlı bir artefakt olabilir; TreeSHAP aşamasında IAT'nin baskınlığı bu açıdan ayrıca incelenmelidir.

| Sınıf | IAT %25 | IAT medyan | IAT %75 |
| --- | --- | --- | --- |
| `BenignTraffic` | 0.00663379 | 166516292.8 | 166521204.6 |
| `Uploading_Attack` | 0.0245891 | 83819676.11 | 167639394 |
| `Backdoor_Malware` | 0.0230171 | 167629668.1 | 167629808.6 |
| `XSS` | 0.0248234 | 167638956.1 | 167639096.6 |
| `SqlInjection` | 0.0138427 | 166481742.1 | 166481818 |
| `CommandInjection` | 0.0142841 | 167638638.2 | 167638783.6 |
| `BrowserHijacking` | 0.00877016 | 166845738.1 | 166845835.6 |

- **Bölme türü sınırı:** Kullanılan CSV sürümünde zaman damgası, oturum, IP veya port sütunu bulunmadığından yalnızca rastgele katmanlı bölme uygulanabilmiştir; kronolojik veya oturum temelli zorlayıcı test düzeni kurulamamıştır (Öneri, Bölüm 2.4).
