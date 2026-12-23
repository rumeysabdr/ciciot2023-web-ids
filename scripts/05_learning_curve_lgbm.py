"""
05_learning_curve_lgbm.py
Faz 1 ogrenme egrisi (AS1): LightGBM, D0, her web saldirisinin EGITIM
kayitlari %25 / %50 / %75 / %100 oraninda kullanilir; Benign ve dogrulama
kumesi sabittir. Her oran 10 tohumla tekrarlanir; degerlendirme dogrulama
(val) kumesindedir.

Alt ornekleme ic ice (nested) yapilir: ayni tohumda %25'in satirlari %50'nin
icinde, %50'ninkiler %75'in icindedir. Boylece oranlar arasindaki fark yalnizca
eklenen veriden gelir.

%95 guven araligi: her (senaryo, oran, sinif) icin 10 tohumun degerleri 1.000
kez yeniden orneklenir (bootstrap) ve ortalamanin %2,5 - %97,5 yuzdelikleri alinir.

Ciktilar (ortak results/<model>_metrics.csv dosyasina DOKUNMAZ):
  results/learning_curve/LGBM_ogrenme_egrisi.csv        (ham: tohum x oran x sinif)
  results/learning_curve/LGBM_ogrenme_egrisi_ozet.csv   (ortalama, ss, %95 GA)
  results/learning_curve/LGBM_ogrenme_egrisi_genel.csv  (tohum x oran genel metrikler)
  reports/figures/LGBM_ogrenme_egrisi_<senaryo>.png
  reports/LGBM_ogrenme_egrisi.md

Kullanim (repo ana klasorunden):
  python scripts/05_learning_curve_lgbm.py
  python scripts/05_learning_curve_lgbm.py --senaryo balanced --tohum-sayisi 2   # hizli deneme
"""

import argparse
import os
import time
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lgbm_ortak import (
    DEGERLENDIRME_KUMESI, LGBM_PARAMS, SENARYOLAR, SENARYO_ADLARI, WEB_IDLERI,
    bin_ayrac, genel_metrikler, md_tablo, model_olustur, veri_yukle,
)
from metrics import LABEL_MAP, evaluate_and_save

MODEL_ADI = "LGBM"
ORANLAR = (0.25, 0.50, 0.75, 1.00)
BOOTSTRAP_TEKRAR = 1000
KLASOR = os.path.join("results", "learning_curve")
HAM_CSV = os.path.join(KLASOR, f"{MODEL_ADI}_ogrenme_egrisi.csv")
OZET_CSV = os.path.join(KLASOR, f"{MODEL_ADI}_ogrenme_egrisi_ozet.csv")
GENEL_CSV = os.path.join(KLASOR, f"{MODEL_ADI}_ogrenme_egrisi_genel.csv")
SEKIL_KLASORU = os.path.join("reports", "figures")
RAPOR_YOLU = os.path.join("reports", "LGBM_ogrenme_egrisi.md")
METRIKLER = ("recall", "precision", "f1", "pr_auc")


def alt_ornekle(train_idx: np.ndarray, y: np.ndarray, oran: float, seed: int) -> np.ndarray:
    """Benign tamamen kalir; her web sinifinin egitim satirlarindan ic ice alt kume alinir."""
    rng = np.random.default_rng(seed)
    secilen = [train_idx[y[train_idx] == 0]]
    for c in WEB_IDLERI:
        idx_c = train_idx[y[train_idx] == c]
        sira = rng.permutation(idx_c)          # ayni tohumda her oran icin ayni sira -> ic ice
        k = int(round(len(idx_c) * oran))
        secilen.append(sira[:k])
    return np.sort(np.concatenate(secilen))


def bootstrap_ga(degerler: np.ndarray, rng) -> tuple:
    if len(degerler) < 2:
        return (float("nan"), float("nan"))
    ornek = rng.choice(degerler, size=(BOOTSTRAP_TEKRAR, len(degerler)), replace=True).mean(axis=1)
    return float(np.percentile(ornek, 2.5)), float(np.percentile(ornek, 97.5))


def senaryo_calistir(senaryo: str, tohum_sayisi: int):
    X, y, splits = veri_yukle(senaryo)
    tohumlar = sorted(splits, key=int)[:tohum_sayisi]
    satirlar, genel = [], []
    for seed_str in tohumlar:
        seed = int(seed_str)
        tr = np.asarray(splits[seed_str]["train"])
        ev = splits[seed_str][DEGERLENDIRME_KUMESI]
        for oran in ORANLAR:
            alt = alt_ornekle(tr, y, oran, seed)
            t0 = time.perf_counter()
            clf = model_olustur(seed).fit(X.iloc[alt], y[alt])
            sure = time.perf_counter() - t0
            y_pred = clf.predict(X.iloc[ev])
            df = evaluate_and_save(y[ev], y_pred, clf.predict_proba(X.iloc[ev]), model=MODEL_ADI,
                                   senaryo=senaryo, seed=seed, save_csv=False)
            sayac = pd.Series(y[alt]).value_counts()
            df.insert(3, "veri_orani", int(oran * 100))
            df["n_egitim"] = [int(sayac.get(i, 0)) for i in sorted(LABEL_MAP)]
            df["kume"] = DEGERLENDIRME_KUMESI
            satirlar.append(df)
            genel.append({"model": MODEL_ADI, "senaryo": senaryo, "seed": seed, "veri_orani": int(oran * 100),
                          **genel_metrikler(y[ev], y_pred), "egitim_sn": round(sure, 2)})
            print(f"{senaryo} | seed {seed} | %{int(oran*100):>3} | web recall {genel[-1]['web_ort_recall']:.3f} | {sure:.1f} sn")
    return pd.concat(satirlar, ignore_index=True), pd.DataFrame(genel)


def ozetle(ham: pd.DataFrame) -> pd.DataFrame:
    kayitlar = []
    for (senaryo, oran, sinif), g in ham.groupby(["senaryo", "veri_orani", "sinif"], sort=False):
        # Her grup icin sabit tohum: hangi senaryolar calistirilirsa calistirilsin ayni GA cikar
        rng = np.random.default_rng(zlib.crc32(f"{senaryo}|{oran}|{sinif}".encode()))
        k = {"model": MODEL_ADI, "senaryo": senaryo, "veri_orani": oran, "sinif": sinif,
             "n_egitim_ort": round(g["n_egitim"].mean(), 1), "tohum_sayisi": len(g)}
        for m in METRIKLER:
            v = g[m].to_numpy()
            alt, ust = bootstrap_ga(v, rng)
            k.update({f"{m}_ort": v.mean(), f"{m}_ss": v.std(ddof=1) if len(v) > 1 else np.nan,
                      f"{m}_ga_alt": alt, f"{m}_ga_ust": ust})
        kayitlar.append(k)
    return pd.DataFrame(kayitlar)


def grafik(ozet: pd.DataFrame, senaryo: str, yol: str):
    mavi, turuncu, metin, ikincil = "#257de0", "#f47230", "#191919", "#666666"
    o = ozet[ozet["senaryo"] == senaryo]
    fig, eksenler = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, c in zip(eksenler.ravel(), WEB_IDLERI):
        s = o[o["sinif"] == LABEL_MAP[c]].sort_values("veri_orani")
        x = s["veri_orani"].to_numpy()
        for m, renk, ad in (("recall", mavi, "Recall"), ("f1", turuncu, "F1")):
            ax.fill_between(x, s[f"{m}_ga_alt"], s[f"{m}_ga_ust"], color=renk, alpha=0.15, linewidth=0)
            ax.plot(x, s[f"{m}_ort"], color=renk, linewidth=2, marker="o", markersize=5, label=ad)
        ax.set_title(LABEL_MAP[c], fontsize=11, color=metin, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels([f"%{v}\n({bin_ayrac(n)})" for v, n in zip(x, s["n_egitim_ort"])], fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(colors=ikincil)
    for ax in eksenler[:, 0]:
        ax.set_ylabel("Doğrulama skoru", color=ikincil)
    for ax in eksenler[1, :]:
        ax.set_xlabel("Eğitimde kullanılan web verisi (satır)", color=ikincil)
    h, l = eksenler[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=2, frameon=False)
    n = int(o["tohum_sayisi"].max())
    fig.suptitle(f"LightGBM öğrenme eğrileri — {SENARYO_ADLARI[senaryo]} senaryo (D0, {n} tohum, gölge: %95 GA)",
                 x=0.01, ha="left", fontsize=13, color=metin)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)


def rapor_yaz(ozet: pd.DataFrame, genel: pd.DataFrame):
    r = ["# LightGBM — Öğrenme Eğrileri (D0)\n"]
    r.append("- **Betik:** `scripts/05_learning_curve_lgbm.py`")
    r.append(f"- **Değerlendirme kümesi:** `{DEGERLENDIRME_KUMESI}` (doğrulama). Test kümesi kilitli, kullanılmadı.")
    r.append("- **Model ayarları:** Varsayılan LightGBM (`" + ", ".join(f"{k}={v}" for k, v in LGBM_PARAMS.items()) +
             "`, `random_state=seed`); dengeleme ve hiperparametre araması yapılmadı.")
    r.append("- **Yöntem:** Her web saldırısının eğitim satırlarının %25 / %50 / %75 / %100'ü kullanıldı; "
             "Benign eğitim satırları ve doğrulama kümesi sabit. Alt kümeler iç içedir.")
    r.append(f"- **Belirsizlik:** Tohumlar arası ortalama ve {BOOTSTRAP_TEKRAR} tekrarlı bootstrap %95 güven aralığı (GA).")
    r.append("- **Doygunluk işareti:** %75 ile %100 arasında recall GA'ları örtüşüyorsa \"evet\" "
             "(Öneri, Bölüm 2.8). Bu betimleyici bir işarettir; tek başına neden göstermez.")
    r.append("- **Not:** Sonuçlar ortak `results/LGBM_metrics.csv` dosyasına değil, ayrı "
             "`results/learning_curve/` dosyalarına yazıldı; ortak CSV şemasında veri oranı sütunu yok. "
             "Ekip ortak bir öğrenme eğrisi şemasına karar verirse bu dosyalar kolayca dönüştürülebilir.\n")

    for senaryo in [s for s in SENARYOLAR if s in set(ozet["senaryo"])]:
        o = ozet[ozet["senaryo"] == senaryo]
        g = genel[genel["senaryo"] == senaryo]
        r.append(f"## {SENARYO_ADLARI[senaryo]} senaryo (`{senaryo}`)\n")
        tablo = []
        for c in WEB_IDLERI:
            s = o[o["sinif"] == LABEL_MAP[c]].set_index("veri_orani")
            satir = {"Sınıf": f"`{LABEL_MAP[c]}`",
                     "Eğitim satırı (%25 / %50 / %75 / %100)": " / ".join(
                         bin_ayrac(s.loc[v, "n_egitim_ort"]) for v in (25, 50, 75, 100))}
            for v in (25, 50, 75, 100):
                satir[f"Recall %{v}"] = (
                    f"{s.loc[v, 'recall_ort']:.3f} [{s.loc[v, 'recall_ga_alt']:.3f}–{s.loc[v, 'recall_ga_ust']:.3f}]")
            tablo.append(satir)
        r.append("**Recall (ortalama [%95 GA])**\n")
        r.append(md_tablo(pd.DataFrame(tablo)))

        tablo = []
        for c in WEB_IDLERI:
            s = o[o["sinif"] == LABEL_MAP[c]].set_index("veri_orani")
            artis_r = s.loc[100, "recall_ort"] - s.loc[25, "recall_ort"]
            son_r = s.loc[100, "recall_ort"] - s.loc[75, "recall_ort"]
            ortusme = not (s.loc[100, "recall_ga_alt"] > s.loc[75, "recall_ga_ust"]
                           or s.loc[75, "recall_ga_alt"] > s.loc[100, "recall_ga_ust"])
            tablo.append({"Sınıf": f"`{LABEL_MAP[c]}`",
                          "F1 %25": f"{s.loc[25, 'f1_ort']:.3f}", "F1 %100": f"{s.loc[100, 'f1_ort']:.3f}",
                          "Recall artışı %25→%100": f"{artis_r:+.3f}",
                          "Recall artışı %75→%100": f"{son_r:+.3f}",
                          "Doygunluk işareti": "evet" if ortusme else "hayır"})
        r.append("\n**Özet: F1 ve recall değişimi**\n")
        r.append(md_tablo(pd.DataFrame(tablo)))

        gg = g.groupby("veri_orani")[["makro_f1", "web_ort_recall", "yanlis_alarm_orani"]].mean().reset_index()
        gg.columns = ["Veri oranı (%)", "Makro-F1", "Web ort. recall", "Yanlış alarm oranı"]
        gg["Makro-F1"] = gg["Makro-F1"].map(lambda v: f"{v:.3f}")
        gg["Web ort. recall"] = gg["Web ort. recall"].map(lambda v: f"{v:.3f}")
        gg["Yanlış alarm oranı"] = gg["Yanlış alarm oranı"].map(lambda v: f"%{v*100:.2f}")
        r.append("\n**Genel metrikler (tohum ortalaması)**\n")
        r.append(md_tablo(gg))
        r.append(f"\n![Öğrenme eğrileri](figures/{MODEL_ADI}_ogrenme_egrisi_{senaryo}.png)\n")

    os.makedirs(os.path.dirname(RAPOR_YOLU), exist_ok=True)
    with open(RAPOR_YOLU, "w", encoding="utf-8") as f:
        f.write("\n".join(r) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--senaryo", choices=["balanced", "realistic", "hepsi"], default="hepsi")
    p.add_argument("--tohum-sayisi", type=int, default=10)
    a = p.parse_args()
    senaryolar = SENARYOLAR if a.senaryo == "hepsi" else (a.senaryo,)

    os.makedirs(KLASOR, exist_ok=True)
    ham_yeni, genel_yeni = [], []
    for s in senaryolar:
        h, g = senaryo_calistir(s, a.tohum_sayisi)
        ham_yeni.append(h)
        genel_yeni.append(g)

    def birlestir(yol, yeni):
        if os.path.exists(yol):
            eski = pd.read_csv(yol)
            eski = eski[~eski["senaryo"].isin(senaryolar)]
            yeni = pd.concat([eski, yeni], ignore_index=True)
        yeni.to_csv(yol, index=False)
        return yeni

    ham = birlestir(HAM_CSV, pd.concat(ham_yeni, ignore_index=True))
    genel = birlestir(GENEL_CSV, pd.concat(genel_yeni, ignore_index=True).round(6))
    ozet = ozetle(ham)
    ozet.round(6).to_csv(OZET_CSV, index=False)
    for s in sorted(set(ozet["senaryo"])):
        grafik(ozet, s, os.path.join(SEKIL_KLASORU, f"{MODEL_ADI}_ogrenme_egrisi_{s}.png"))
    rapor_yaz(ozet, genel)
    print(f"Kaydedildi: {HAM_CSV}, {OZET_CSV}, {RAPOR_YOLU}")


if __name__ == "__main__":
    main()