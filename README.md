# CICIoT2023 Veri Setinde Az Örnekli Web Saldırılarının Tespiti (Web-IDS)

## Proje Hakkında

Nesnelerin İnterneti (IoT) ağlarında DDoS gibi yüksek hacimli saldırılar kolayca tespit edilebilirken, **web tabanlı ve az örnekli saldırılar** devasa normal trafik ve diğer saldırı türleri arasında kaybolarak yüksek yanlış negatif (kaçırılan saldırı) oranlarına yol açmaktadır.

Bu proje, **CICIoT2023** veri setinin (169 parça, 46.686.579 satır, 47 özellik) içerisinden ayıklanan **6 az örnekli web saldırısı** ve **Normal (Benign)** trafik üzerinde yüksek başarımlı, açıklanabilir bir makine öğrenmesi tabanlı Saldırı Tespit Sistemi (IDS) geliştirmeyi amaçlar.

### Hedef Sınıflar ve Ham Veri Dağılımı
| Sınıf Adı | Tür | Ham Satır Sayısı |
| :--- | :--- | :---: |
| `BenignTraffic` | Normal Trafik | 1.098.195 |
| `BrowserHijacking` | Web Saldırısı | 5.859 |
| `CommandInjection` | Web Saldırısı | 5.409 |
| `SqlInjection` | Web Saldırısı | 5.245 |
| `XSS` | Web Saldırısı | 3.846 |
| `Backdoor_Malware` | Web Saldırısı | 3.218 |
| `Uploading_Attack` | Web Saldırısı | 1.252 |

### Metodoloji ve Teknoloji Yığını
* **Veri İşleme:** `NaN`/`Inf` temizliği, birebir tekrar eden (duplicate) satırların ve sıfır varyanslı sabit sütunların ayıklanması, veri sızıntısı (data leakage) testleri.
* **Deney Tasarımı:** Farklı `Benign` oranlarında senaryo karşılaştırmaları, 10 farklı rastgele tohum (10-seed) ile istatistiksel olarak kararlı değerlendirme ve öğrenme eğrileri (learning curves).
* **Modelleme & Açıklanabilirlik:** Random Forest, XGBoost, LightGBM, veri dengeleme (SMOTE / SMOTE-ENN) ve TreeSHAP tabanlı hata/özellik analizi.
* **Teknolojiler:** Python 3.13, Pandas, PyArrow, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn.

---

## Ekip ve Görev Dağılımı

| Ekip Üyesi | Rol | Sorumluluk Alanı |
| :--- | :--- | :--- |
| **Rümeysa Bodur** | Proje Kaptanı / Modelleme | Repo yönetimi, PR inceleme, temel model hattı (Random Forest) ve sistem entegrasyonu |
| **Özge Külünk** | Veri & Altyapı Sorumlusu | Veri temizleme (`02_clean.py`), Benign senaryoları, 10-seed bölme ve sızıntı testleri |
| **Yağmur Çok** | Modelleme & Analiz | XGBoost eğitimi, hata matrisleri, öğrenme eğrileri ve sınıf bazlı karşılaştırma grafikleri |

---

## Proje Klasör Yapısı

```text
ciciot2023-web-ids/
├── data/
│   ├── raw/          # Ham CSV dosyaları (GitHub'a gönderilmez)
│   └── processed/    # raw_filtered.parquet ve temizlenmiş veriler (GitHub'a gönderilmez)
├── scripts/          # Çalıştırılabilir Python kodları (01_extract.py, 02_clean.py, ...)
├── results/          # Metrik tabloları ve üretilen grafikler
├── reports/          # Ara rapor ve sunum dosyaları
├── requirements.txt  # Sabitlenmiş kütüphane sürümleri
└── .gitignore        # Veri dosyalarını ve venv klasörünü Git dışında tutar
```

---

## Ekip İçin Adım Adım Çalışma Rehberi

> **Altın Kural:** Kimse doğrudan `main` dalına (branch) kod yazıp pushlamaz. Herkes kendi dalında çalışır, işi bitince Pull Request (PR) açar.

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
3. Google Drive'dan paylaşılan **`raw_filtered.parquet`** (105 MB) dosyasını indir ve şu klasörün içine yerleştir:
   ```text
   data/processed/raw_filtered.parquet
   ```

---

### Adım 2: Koda Başlamadan Önce GitHub ile Eşitle ve Kendi Dalına (Branch) Geç

Bilgisayarında her yeni oturuma başladığında, diğer arkadaşlarının eklediği güncel kodları almadan **asla kod yazmaya başlama.**

**A) Yeni bir göreve başlıyorsan (Önce `main`'i güncelle, sonra yeni dal aç):**
```powershell
git checkout main
git pull origin main
git checkout -b feat/adiniz-gorev-adi
```
*Örnek:* `git checkout -b feat/ozge-data-cleaning` veya `git checkout -b feat/yagmur-xgboost`

**B) Daha önce açtığın kendi dalında devam ediyorsan (`main`'deki yenilikleri kendi dalına çek):**
```powershell
git checkout main
git pull origin main
git checkout feat/adiniz-gorev-adi
git merge main
```

---

### Adım 3: Kodunu Yaz ve Çalıştır

1. Terminal satırının başında `(venv)` yazdığından emin ol. Yazmıyorsa aktif et:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Kodunu `scripts/` klasörü altına yaz ve çalıştırarak test et (ör. `python scripts/02_clean.py`).

---

### Adım 4: Değişiklikleri Kontrol Et, Commit At ve Pushla

Kodun hatasız çalıştığında sırasıyla şu 4 komutu uygula:

1. **Kontrol et:** Hangi dosyaların değiştiğini gör (`data/` veya `venv/` kesinlikle listede olmamalı):
   ```powershell
   git status
   ```
2. **Ekle:** Sadece değiştirdiğin/eklediğin dosyaları seç:
   ```powershell
   git add scripts/ilgili_dosya.py
   ```
3. **Kaydet (Commit):** Ne yaptığını kısa ve net yaz:
   ```powershell
   git commit -m "feat: veri temizleme ve duplicate kontrolu eklendi"
   ```
4. **GitHub'a Gönder (Push):** Kendi dalına gönder:
   ```powershell
   git push -u origin feat/adiniz-gorev-adi
   ```

---

### Adım 5: Pull Request (PR) Aç

1. Push işleminden sonra GitHub repo sayfasına gir.
2. Üstte çıkan **"Compare & pull request"** butonuna tıkla.
3. Yaptığın işi ve test çıktısını 2–3 maddeyle özetleyip PR'ı oluştur. Kaptan kontrolünden sonra kodun `main` dalına birleştirilir.