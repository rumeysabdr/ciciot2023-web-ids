# 01 — Ham Veri Ayıklama ve Doğrulama Raporu

- **Kaynak:** CICIoT2023 (Kaggle aynası: `madhavmalhotra/unb-cic-iot-dataset`)
- **İşlem Ortamı:** Google Colab (`scripts/01_extract.py`)
- **Taranan Dosya Sayısı:** 169 adet `part-*.csv`
- **Toplam Taranan Satır:** 46.686.579 (Orijinal UNB verisiyle birebir)
- **Özellik (Sütun) Sayısı:** 47 (46 özellik + 1 `label`)
- **Çıktı Dosyası:** `data/processed/raw_filtered.parquet` (105.77 MB, Snappy sıkıştırmalı)

## Ayıklanan Sınıf Dağılımı

| Sınıf | Tür | Satır Sayısı |
| :--- | :--- | :---: |
| `BenignTraffic` | Normal | 1.098.195 |
| `BrowserHijacking` | Web Saldırısı | 5.859 |
| `CommandInjection` | Web Saldırısı | 5.409 |
| `SqlInjection` | Web Saldırısı | 5.245 |
| `XSS` | Web Saldırısı | 3.846 |
| `Backdoor_Malware` | Web Saldırısı | 3.218 |
| `Uploading_Attack` | Web Saldırısı | 1.252 |
| **Toplam (6 Web Saldırısı)** | **Saldırı** | **24.829** |
| **Genel Toplam** | **Tümü** | **1.123.024** |