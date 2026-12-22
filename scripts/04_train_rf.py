"""
04_train_rf.py
Faz 1 (D0 - Ham Veri) Random Forest egitimi: 2 senaryo x 10 tohum.
Degerlendirme DOGRULAMA (val) kumesinde yapilir; test kumesi kilitlidir.

Ciktilar:
  results/RF_metrics.csv                   (ortak sema: model, senaryo, seed, sinif, recall, precision, f1, pr_auc, fpr)
  results/RF_genel_metrikler.csv           (seed bazinda makro-F1, MCC, web ortalama recall, yanlis alarm, egitim suresi)
  reports/figures/RF_<senaryo>_hata_matrisi.png
  reports/RF_D0_sonuclar.md

Kullanim (repo ana klasorunden):
  python scripts/04_train_rf.py                    # iki senaryo, 10 tohum
  python scripts/04_train_rf.py --senaryo balanced
  python scripts/04_train_rf.py --senaryo realistic
  python scripts/04_train_rf.py --tohum-sayisi 2   # hizli deneme
  python scripts/04_train_rf.py --smoke-test
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from metrics import LABEL_MAP, SINIF_IDLERI, evaluate_and_save
from rf_ortak import (
    DEGERLENDIRME_KUMESI, RF_PARAMS, SENARYOLAR, SENARYO_ADLARI, bin_ayrac,
    eski_satirlari_sil, genel_metrikler, karisiklik, md_tablo, model_olustur,
    ort_ss, veri_yukle,
)

MODEL_ADI = "RF"
METRIK_CSV = os.path.join("results", f"{MODEL_ADI}_metrics.csv")
GENEL_CSV = os.path.join("results", f"{MODEL_ADI}_genel_metrikler.csv")
CM_CSV = os.path.join("results", f"{MODEL_ADI}_cm_toplam.csv")
SEKIL_KLASORU = os.path.join("reports", "figures")
RAPOR_YOLU = os.path.join("reports", "RF_D0_sonuclar.md")
SINIF_ADLARI = [LABEL_MAP[i] for i in SINIF_IDLERI]
TERS_ETIKET = {v: k for k, v in LABEL_MAP.items()}


def hata_matrisi_ciz(cm_ref: np.ndarray, cm_toplam: np.ndarray, senaryo: str, ref_seed: int,
                     n_tohum: int, yol: str):
    """Sol: referans tohumda (seed=0) adet. Sag: tum tohumlarin toplaminda satir yuzdesi
    (her gercek sinifin yuzde kaci hangi sinif olarak tahmin edildi)."""
    yuzde = cm_toplam / cm_toplam.sum(axis=1, keepdims=True) * 100
    fig, eksenler = plt.subplots(1, 2, figsize=(19, 8))
    sns.heatmap(cm_ref, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=SINIF_ADLARI, yticklabels=SINIF_ADLARI, ax=eksenler[0])
    eksenler[0].set_title(f"Adet (tohum {ref_seed}, doğrulama kümesi)")
    sns.heatmap(yuzde, annot=True, fmt=".1f", cmap="Blues", cbar=False, vmin=0, vmax=100,
                xticklabels=SINIF_ADLARI, yticklabels=SINIF_ADLARI, ax=eksenler[1])
    eksenler[1].set_title(f"Satır yüzdesi (%) — {n_tohum} tohumun toplamı")
    for ax in eksenler:
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)
        for t in ax.get_xticklabels():
            t.set_ha("right")
    fig.suptitle(f"Random Forest Hata Matrisi — {SENARYO_ADLARI[senaryo]} senaryo (D0)", fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)


def run_smoke_test():
    """Gercek bolme dosyalari gelmeden hattin calistigini dogrular."""
    ham_yol = os.path.join("data", "processed", "raw_filtered.parquet")
    print(f"[SMOKE TEST] Yukleniyor: {ham_yol}")
    df = pd.read_parquet(ham_yol)

    parcalar = [
        grup.sample(min(len(grup), 500), random_state=42)
        for _, grup in df.groupby("label")
    ]
    df = pd.concat(parcalar, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    X = df.drop(columns=["label"])
    y = df["label"].map(TERS_ETIKET).values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    clf = model_olustur(42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    y_proba = clf.predict_proba(X_val)

    sonuc_df = evaluate_and_save(
        y_val,
        y_pred,
        y_proba,
        model="RF_SMOKE",
        senaryo="smoke_test",
        seed=42,
        save_csv=False,
    )
    print("\n=== SMOKE TEST SONUCU ===")
    print(sonuc_df.to_string(index=False))


def cm_kaydet(senaryo: str, cm_toplam: np.ndarray):
    eski_satirlari_sil(CM_CSV, senaryo)
    satirlar = [
        {"senaryo": senaryo, "gercek_id": i, "tahmin_id": j, "adet": int(cm_toplam[i, j])}
        for i in SINIF_IDLERI
        for j in SINIF_IDLERI
    ]
    df = pd.DataFrame(satirlar)
    var = os.path.exists(CM_CSV)
    df.to_csv(CM_CSV, mode="a", header=not var, index=False)


def cm_yukle() -> dict:
    if not os.path.exists(CM_CSV):
        return {}
    df = pd.read_csv(CM_CSV)
    sonuc = {}
    for s in SENARYOLAR:
        alt = df[df["senaryo"] == s]
        if len(alt):
            cm = np.zeros((len(SINIF_IDLERI), len(SINIF_IDLERI)), dtype=int)
            for _, row in alt.iterrows():
                cm[int(row["gercek_id"]), int(row["tahmin_id"])] = int(row["adet"])
            sonuc[s] = cm
    return sonuc


def senaryo_calistir(senaryo: str, tohum_sayisi: int):
    X, y, splits = veri_yukle(senaryo)
    tohumlar = sorted(splits, key=int)[:tohum_sayisi]
    eski_satirlari_sil(METRIK_CSV, senaryo)

    genel, cm_toplam, cm_ref = [], None, None
    ref_seed = int(tohumlar[0])
    for seed_str in tohumlar:
        seed = int(seed_str)
        tr = splits[seed_str]["train"]
        ev = splits[seed_str][DEGERLENDIRME_KUMESI]

        clf = model_olustur(seed)
        t0 = time.perf_counter()
        clf.fit(X.iloc[tr], y[tr])
        sure = time.perf_counter() - t0

        y_pred = clf.predict(X.iloc[ev])
        y_proba = clf.predict_proba(X.iloc[ev])
        evaluate_and_save(y[ev], y_pred, y_proba, model=MODEL_ADI, senaryo=senaryo, seed=seed, save_csv=True)

        cm = karisiklik(y[ev], y_pred)
        cm_toplam = cm if cm_toplam is None else cm_toplam + cm
        if seed == 0 or cm_ref is None:
            if seed == 0:
                ref_seed = 0
                cm_ref = cm
            elif cm_ref is None:
                ref_seed = seed
                cm_ref = cm
        genel.append({"model": MODEL_ADI, "senaryo": senaryo, "seed": seed, "kume": DEGERLENDIRME_KUMESI,
                      **genel_metrikler(y[ev], y_pred), "egitim_sn": round(sure, 2)})
        print(f"Tamamlandi -> {senaryo} | seed {seed} | makro-F1 {genel[-1]['makro_f1']:.3f} | "
              f"MCC {genel[-1]['mcc']:.3f} | {sure:.1f} sn")

    cm_yolu = os.path.join(SEKIL_KLASORU, f"{MODEL_ADI}_{senaryo}_hata_matrisi.png")
    hata_matrisi_ciz(cm_ref, cm_toplam, senaryo, ref_seed, len(tohumlar), cm_yolu)
    cm_kaydet(senaryo, cm_toplam)

    g_df = pd.DataFrame(genel)
    print(f"\n=== RF D0 OZET ({senaryo.upper()} - {len(tohumlar)} SEED VAL ORTALAMASI) ===")
    print(f"Makro-F1        : {ort_ss(g_df['makro_f1'])}")
    print(f"MCC             : {ort_ss(g_df['mcc'])}")
    print(f"Web Ort. Recall : {ort_ss(g_df['web_ort_recall'])}")
    print(f"Yanlis Alarm    : {ort_ss(g_df['yanlis_alarm_orani'] * 100, 2)} %")
    print(f"Ort. Egitim Sn  : {g_df['egitim_sn'].mean():.1f} sn")
    print(f"Hata matrisi    : {cm_yolu}\n")
    return g_df, cm_toplam


def rapor_yaz(genel_df: pd.DataFrame, cm_toplamlar: dict):
    metrik = pd.read_csv(METRIK_CSV)
    r = ["# Random Forest — D0 (Ham Veri) Sonuçları\n"]
    r.append("- **Betik:** `scripts/04_train_rf.py`")
    r.append(f"- **Değerlendirme kümesi:** `{DEGERLENDIRME_KUMESI}` (doğrulama). Test kümesi kilitli, kullanılmadı.")
    r.append("- **Dengeleme:** Yok (D0). SMOTE, `class_weight=\"balanced\"` veya hiperparametre araması yapılmadı; sabit varsayılan ayarlar:")
    r.append("  `" + ", ".join(f"{k}={v}" for k, v in RF_PARAMS.items()) + "`, `random_state=seed` (diğer tüm parametreler scikit-learn varsayılanları)")
    r.append("- **Değerler:** Tohumlar arası ortalama ± standart sapma.")
    r.append("- **Not:** Tablodaki sınıf bazlı FPR, o sınıf için bire-karşı-diğerleri FP/(FP+TN) değeridir "
             "(`metrics.py`). `BenignTraffic` satırındaki FPR, saldırıların Normal sanılma oranıdır; "
             "Normal trafiğin saldırı sanılma oranı her senaryonun özetindeki \"Yanlış alarm oranı\" satırındadır.\n")

    for senaryo in cm_toplamlar:
        alt = metrik[metrik["senaryo"] == senaryo]
        g = genel_df[genel_df["senaryo"] == senaryo]
        r.append(f"## {SENARYO_ADLARI[senaryo]} senaryo (`{senaryo}`) — {g['seed'].nunique()} tohum\n")
        r.append(f"- **Makro-F1:** {ort_ss(g['makro_f1'])}")
        r.append(f"- **MCC:** {ort_ss(g['mcc'])}")
        r.append(f"- **Web saldırıları ortalama recall:** {ort_ss(g['web_ort_recall'])}")
        r.append(f"- **Yanlış alarm oranı** (Normal trafiğin saldırı sanılma oranı): "
                 f"{ort_ss(g['yanlis_alarm_orani'] * 100, 2)} %")
        r.append(f"- **Ortalama eğitim süresi:** {g['egitim_sn'].mean():.1f} sn\n")

        satirlar = []
        for sinif in SINIF_ADLARI:
            s = alt[alt["sinif"] == sinif]
            satirlar.append({"Sınıf": f"`{sinif}`", "Recall": ort_ss(s["recall"]),
                             "Precision": ort_ss(s["precision"]), "F1": ort_ss(s["f1"]),
                             "PR-AUC": ort_ss(s["pr_auc"]), "FPR": ort_ss(s["fpr"], 4)})
        r.append(md_tablo(pd.DataFrame(satirlar)))

        cm = cm_toplamlar[senaryo]
        yuzde = cm / cm.sum(axis=1, keepdims=True) * 100
        karisma = []
        for i in SINIF_IDLERI:
            for j in SINIF_IDLERI:
                if i != j and cm[i, j] > 0:
                    karisma.append({"Gerçek sınıf": f"`{LABEL_MAP[i]}`", "Tahmin": f"`{LABEL_MAP[j]}`",
                                    "Satırın %'si": round(float(yuzde[i, j]), 1),
                                    "Adet (tüm tohumlar)": bin_ayrac(cm[i, j])})
        karisma = sorted(karisma, key=lambda d: -d["Satırın %'si"])[:8]
        r.append("\n**En çok karışan sınıf çiftleri** (gerçek sınıfın yüzde kaçı yanlış sınıfa gitti):\n")
        r.append(md_tablo(pd.DataFrame(karisma)))
        r.append(f"\n![Hata matrisi](figures/{MODEL_ADI}_{senaryo}_hata_matrisi.png)\n")

    os.makedirs(os.path.dirname(RAPOR_YOLU), exist_ok=True)
    with open(RAPOR_YOLU, "w", encoding="utf-8") as f:
        f.write("\n".join(r) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--senaryo", choices=["balanced", "realistic", "hepsi"], default="hepsi")
    p.add_argument("--tohum-sayisi", type=int, default=10)
    p.add_argument("--smoke-test", action="store_true", help="Ham veriden kucuk orneklemle hizli test yapar")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test()
        return

    senaryolar = SENARYOLAR if a.senaryo == "hepsi" else (a.senaryo,)
    genel_parcalar = []
    for s in senaryolar:
        g, _ = senaryo_calistir(s, a.tohum_sayisi)
        genel_parcalar.append(g)

    genel_df = pd.concat(genel_parcalar, ignore_index=True)
    for s in senaryolar:
        eski_satirlari_sil(GENEL_CSV, s)
    var = os.path.exists(GENEL_CSV)
    genel_df.round(6).to_csv(GENEL_CSV, mode="a", header=not var, index=False)
    genel_tum = pd.read_csv(GENEL_CSV)

    tum_cm = cm_yukle()
    rapor_yaz(genel_tum, tum_cm)
    print(f"Kaydedildi: {METRIK_CSV}, {GENEL_CSV}, {RAPOR_YOLU}")


if __name__ == "__main__":
    main()
