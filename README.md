# CICIoT2023 Veri Setinde Az Örnekli Web Saldırılarının Tespiti (Web-IDS)

**Ekip:** Rümeysa Bodur, Özge Külünk, Yağmur Çok  
**Danışman:** Arş. Gör. Dr. Mustafa Yazıcı

## Proje Hakkında

Nesnelerin İnterneti (IoT) ağlarında DDoS gibi yüksek hacimli saldırılar kolayca tespit edilebilirken, **web tabanlı ve az örnekli saldırılar** devasa normal trafik ve diğer saldırı türleri arasında kaybolarak yüksek yanlış negatif (kaçırılan saldırı) oranlarına yol açmaktadır.

Bu proje, **CICIoT2023** veri seti (169 parça, 46.686.579 satır, 47 özellik) içerisinden ayıklanan **6 az örnekli web saldırısı** ve **Normal (`BenignTraffic`)** trafik üzerinde makine öğrenmesi tabanlı, açıklanabilir bir Saldırı Tespit Sistemi (IDS) geliştirmeyi amaçlar.

### Proje Yol Haritası
* **Faz 1 — Veri Hattı ve Temel (Baseline / D0) Modeller:** Ham veriden hedef sınıfların ayıklanması, kalite kontrol ve temizlik, iki farklı Normal trafik senaryosu, 10 tohumlu (10-seed) katmanlı bölme, sıfır sızıntı testi, **Random Forest, LightGBM ve XGBoost** modellerinin ham veriyle kıyaslanması ve %25–%100 öğrenme eğrileri.
* **Faz 2 — Veri Dengeleme, Optimizasyon ve Açıklanabilirlik (XAI):** SMOTE / SMOTE-ENN tabanlı dengeleme deneyleri, hiperparametre optimizasyonu, TreeSHAP ile özellik/hata analizi ve sistem entegrasyonu.

---

## Sabit Etiket Haritası (Label Mapping) ve Ham Veri Dağılımı

Tüm kodlarda ve modellerde aşağıdaki numaralandırma **kilitlidir**:

| Etiket ID | Sınıf Adı | Tür | Ham Satır Sayısı |
| :---: | :--- | :--- | :---: |
| `0` | `BenignTraffic` | Normal Trafik | 1.098.195 |
| `1` | `Uploading_Attack` | Web Saldırısı | 1.252 |
| `2` | `Backdoor_Malware` | Web Saldırısı | 3.218 |
| `3` | `XSS` | Web Saldırısı | 3.846 |
| `4` | `SqlInjection` | Web Saldırısı | 5.245 |
| `5` | `CommandInjection` | Web Saldırısı | 5.409 |
| `6` | `BrowserHijacking` | Web Saldırısı | 5.859 |

---

## Ekip ve Modül Sorumlulukları

| Modül | Rümeysa Bodur | Özge Külünk | Yağmur Çok |
| :--- | :--- | :--- | :--- |
| **Veri Hattı** | Repo altyapısı, `01_extract.py`, `raw_filtered.parquet` | `02_clean.py` (NaN/Inf/duplicate/çelişki temizliği, 0–6 etiketleme, `clean_all.parquet`, `cleaning_stats.csv`) | `03_split_verify.py` (`balanced_clean.parquet`, `realistic_clean.parquet`, 10-seed `splits_10seeds.json`, 0 sızıntı testi, `data_inventory_report.md`) |
| **Modelleme & Analiz** | **Random Forest** (eğitim, hata matrisi, %25–%100 öğrenme eğrisi) | **LightGBM** (eğitim, hata matrisi, %25–%100 öğrenme eğrisi) | **XGBoost** (eğitim, hata matrisi, %25–%100 öğrenme eğrisi) |
| **Entegrasyon** | Tüm model çıktılarının tek ortamda birleştirilmesi ve karşılaştırmalı raporlama | Tüm model çıktılarının tek ortamda birleştirilmesi ve karşılaştırmalı raporlama | Tüm model çıktılarının tek ortamda birleştirilmesi ve karşılaştırmalı raporlama |

---

## Ortak Teknik Kurallar

1. **Aynı Veri ve Bölme:** Tüm modeller ortak üretilen temiz `.parquet` dosyalarını ve `splits_10seeds.json` indekslerini kullanır; bağımsız bölme yapılmaz.
2. **Göreceli Yollar:** Kodlarda `C:\Users\...` gibi yerel dosya yolları kullanılmaz; yalnızca `data/processed/...` şeklinde göreceli yollar yazılır.
3. **Teslim Formatı:** Denemeler `.ipynb` olabilir ancak repoya eklenen nihai kodlar çalıştırılabilir `.py` dosyalarıdır.
4. **Dengeleme Kuralı (Faz 1):** Temel (D0) kıyaslama aşamasında SMOTE veya yapay çoğaltma uygulanmaz; modeller ham veri üzerinde değerlendirilir.
5. **Sabit Çıktı Şeması (`.csv`):** Model metrikleri `results/` klasörüne birebir aynı sütun adlarıyla kaydedilir:  
   `model, senaryo, seed, sinif, recall, precision, f1, pr_auc, fpr`
6. **Dil Birliği:** Tüm grafik başlıkları ve eksen isimleri Türkçe hazırlanır.

---

## Proje Klasör Yapısı

```text
ciciot2023-web-ids/
├── data/
│   ├── raw/          # Ham CSV dosyaları (GitHub'a gönderilmez)
│   └── processed/    # raw_filtered.parquet ve temizlenmiş veriler (GitHub'a gönderilmez)
├── scripts/          # Çalıştırılabilir Python kodları (01_extract.py, 02_clean.py, ...)
├── results/          # Metrik CSV tabloları ve üretilen grafikler
├── reports/          # Veri raporları ve analiz dokümanları
├── requirements.txt  # Sabitlenmiş kütüphane sürümleri
└── .gitignore        # Veri dosyalarını ve venv klasörünü Git dışında tutar
```

---

## Ekip İçin Adım Adım Çalışma Rehberi

> **Altın Kural:** Doğrudan `main` dalına (branch) kod yazıp pushlanmaz. Her görev kendi dalında geliştirilir ve Pull Request (PR) ile birleştirilir.

### Adım 1: İlk Kurulum (Sadece İlk Gün 1 Kez Yapılır)

1. Terminalde (PowerShell) projeyi bilgisayarına çek ve klasöre gir:
   ```powershell
   git clone [https://github.com/rumeysabdr/ciciot2023-web-ids.git](https://github.com/rumeysabdr/ciciot2023-web-ids.git)
   cd ciciot2023-web-ids
   ```
2. Sanal ortamı (`venv`) oluştur, aktif et ve gerekli kütüphaneleri kur:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Google Drive üzerinden paylaşılan **`raw_filtered.parquet`** (105 MB) dosyasını indir ve şu klasörün içine yerleştir:
   ```text
   data/processed/raw_filtered.parquet
   ```

### Adım 2: Koda Başlamadan Önce GitHub ile Eşitle ve Kendi Dalına (Branch) Geç

**A) Yeni bir göreve başlıyorsan:**
```powershell
git checkout main
git pull origin main
git checkout -b feat/adiniz-gorev-adi
```

**B) Daha önce açtığın kendi dalında devam ediyorsan:**
```powershell
git checkout main
git pull origin main
git checkout feat/adiniz-gorev-adi
git merge main
```

### Adım 3: Kodunu Yaz ve Çalıştır

Terminal satırının başında `(venv)` yazdığından emin ol (yazmıyorsa `.\venv\Scripts\Activate.ps1` çalıştır) ve kodunu `scripts/` altında test et.

### Adım 4: Kontrol Et, Commit At ve Pushla

```powershell
git status
git add scripts/ilgili_dosya.py
git commit -m "feat: yaptigin degisikligin kisa ozeti"
git push -u origin feat/adiniz-gorev-adi
```

### Adım 5: Pull Request (PR) Aç

Push sonrası GitHub repo sayfasında çıkan **"Compare & pull request"** butonuna tıkla, yaptığın işi kısaca özetleyip PR'ı aç. Kontrol sonrası `main` dalına birleştirilir.