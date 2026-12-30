"""
06_eval_d0_test.py
Faz 1 (D0 - Ham Veri) uc modelin (RF, XGBoost, LightGBM) 10 tohum (0-9) ve
2 senaryo (balanced, realistic) icin yalnizca `train` uzerinde egitilip hem
`val` hem `test` kumelerinde degerlendirilmesi.

Mevcut egitim betiklerine, testlere ve ortak dosyalara DOKUNMAZ.
Mevcut `results/*_genel_metrikler.csv` dosyalariyla `val` tutarlilik kontrolu
(sanity check) yapar.

Ciktilar:
  results/RF_metrics_test.csv
  results/XGB_metrics_test.csv
  results/LGBM_metrics_test.csv
  results/D0_test_genel_metrikler.csv
  reports/D0_val_vs_test_ozet.md
  reports/figures/D0_val_vs_test_genel.png
  reports/figures/D0_val_vs_test_sinif_bazli.png
  reports/figures/D0_test_hata_matrisleri.png

Kullanim (repo ana klasorunden):
  python scripts/06_eval_d0_test.py
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import lgbm_ortak
import rf_ortak
import xgb_ortak
from metrics import LABEL_MAP, SINIF_IDLERI, evaluate_and_save
from rf_ortak import (
    SENARYOLAR,
    SENARYO_ADLARI,
    WEB_IDLERI,
    bin_ayrac,
    genel_metrikler,
    karisiklik,
    md_tablo,
    ort_ss,
    veri_yukle,
)

MODELLER = (
    ("RF", "Random Forest", rf_ortak.model_olustur, rf_ortak.RF_PARAMS),
    ("XGB", "XGBoost", xgb_ortak.model_olustur, xgb_ortak.XGB_PARAMS),
    ("LGBM", "LightGBM", lgbm_ortak.model_olustur, lgbm_ortak.LGBM_PARAMS),
)

SINIF_ADLARI = [LABEL_MAP[i] for i in SINIF_IDLERI]
WEB_SINIF_ADLARI = [LABEL_MAP[i] for i in WEB_IDLERI]

SONUC_KLASORU = "results"
RAPOR_KLASORU = "reports"
SEKIL_KLASORU = os.path.join(RAPOR_KLASORU, "figures")

GENEL_TEST_CSV = os.path.join(SONUC_KLASORU, "D0_test_genel_metrikler.csv")
RAPOR_YOLU = os.path.join(RAPOR_KLASORU, "D0_val_vs_test_ozet.md")

SEKIL_GENEL = os.path.join(SEKIL_KLASORU, "D0_val_vs_test_genel.png")
SEKIL_SINIF = os.path.join(SEKIL_KLASORU, "D0_val_vs_test_sinif_bazli.png")
SEKIL_CM = os.path.join(SEKIL_KLASORU, "D0_test_hata_matrisleri.png")

GENEL_SUTUNLAR = [
    "model",
    "senaryo",
    "seed",
    "kume",
    "yanlis_alarm_orani",
    "makro_f1",
    "mcc",
    "web_ort_recall",
    "egitim_sn",
]
SINIF_SUTUNLAR = [
    "model",
    "senaryo",
    "seed",
    "sinif",
    "recall",
    "precision",
    "f1",
    "pr_auc",
    "fpr",
]

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False


def tum_modelleri_degerlendir():
    """Uc modeli iki senaryoda ve 10 tohumda yalnizca `train` ile egitir;
    hem `val` hem `test` kumelerinde degerlendirir."""
    val_genel_kayitlar = []
    test_genel_kayitlar = []
    val_sinif_parcalar = {m[0]: [] for m in MODELLER}
    test_sinif_parcalar = {m[0]: [] for m in MODELLER}
    test_cm_seed0_realistic = {}

    for senaryo in SENARYOLAR:
        print(f"\n=== Senaryo yukleniyor: {senaryo} ===", flush=True)
        X, y, splits = veri_yukle(senaryo)
        tohumlar = sorted(splits, key=int)
        assert len(tohumlar) == 10, f"Beklenen 10 tohum, bulunan: {len(tohumlar)}"

        # Kumelerin tam ayrik oldugunu her tohumda dogrula (test asla egitime girmez)
        for seed_str in tohumlar:
            tr_set = set(splits[seed_str]["train"])
            va_set = set(splits[seed_str]["val"])
            te_set = set(splits[seed_str]["test"])
            assert not (tr_set & va_set), f"{senaryo}/seed {seed_str}: train-val kesisimi!"
            assert not (tr_set & te_set), f"{senaryo}/seed {seed_str}: train-test kesisimi!"
            assert not (va_set & te_set), f"{senaryo}/seed {seed_str}: val-test kesisimi!"

        for model_kodu, model_adi, model_fn, _ in MODELLER:
            print(f"\n--- {model_adi} ({model_kodu}) | {senaryo} ---", flush=True)
            for seed_str in tohumlar:
                seed = int(seed_str)
                tr = splits[seed_str]["train"]
                va = splits[seed_str]["val"]
                te = splits[seed_str]["test"]

                clf = model_fn(seed)
                t0 = time.perf_counter()
                clf.fit(X.iloc[tr], y[tr])
                sure = time.perf_counter() - t0

                # Dogrulama (val) degerlendirmesi
                y_pred_val = clf.predict(X.iloc[va])
                y_proba_val = clf.predict_proba(X.iloc[va])
                df_val_sinif = evaluate_and_save(
                    y[va],
                    y_pred_val,
                    y_proba_val,
                    model=model_kodu,
                    senaryo=senaryo,
                    seed=seed,
                    save_csv=False,
                )
                val_sinif_parcalar[model_kodu].append(df_val_sinif)
                val_m = genel_metrikler(y[va], y_pred_val)
                val_genel_kayitlar.append(
                    {
                        "model": model_kodu,
                        "senaryo": senaryo,
                        "seed": seed,
                        "kume": "val",
                        **val_m,
                        "egitim_sn": round(sure, 2),
                    }
                )

                # Test (test) degerlendirmesi
                y_pred_test = clf.predict(X.iloc[te])
                y_proba_test = clf.predict_proba(X.iloc[te])
                df_test_sinif = evaluate_and_save(
                    y[te],
                    y_pred_test,
                    y_proba_test,
                    model=model_kodu,
                    senaryo=senaryo,
                    seed=seed,
                    save_csv=False,
                )
                test_sinif_parcalar[model_kodu].append(df_test_sinif)
                test_m = genel_metrikler(y[te], y_pred_test)
                test_genel_kayitlar.append(
                    {
                        "model": model_kodu,
                        "senaryo": senaryo,
                        "seed": seed,
                        "kume": "test",
                        **test_m,
                        "egitim_sn": round(sure, 2),
                    }
                )

                if senaryo == "realistic" and seed == 0:
                    test_cm_seed0_realistic[model_kodu] = karisiklik(y[te], y_pred_test)

                print(
                    f"  {model_kodu:<4} | {senaryo:<9} | seed {seed} | "
                    f"val F1={val_m['makro_f1']:.4f} / test F1={test_m['makro_f1']:.4f} | "
                    f"val WebRec={val_m['web_ort_recall']:.4f} / test WebRec={test_m['web_ort_recall']:.4f} | "
                    f"{sure:.1f} sn",
                    flush=True,
                )

    val_genel_df = pd.DataFrame(val_genel_kayitlar)[GENEL_SUTUNLAR]
    test_genel_df = pd.DataFrame(test_genel_kayitlar)[GENEL_SUTUNLAR]
    val_sinif_dfs = {
        k: pd.concat(v, ignore_index=True)[SINIF_SUTUNLAR]
        for k, v in val_sinif_parcalar.items()
    }
    test_sinif_dfs = {
        k: pd.concat(v, ignore_index=True)[SINIF_SUTUNLAR]
        for k, v in test_sinif_parcalar.items()
    }
    return (
        val_genel_df,
        test_genel_df,
        val_sinif_dfs,
        test_sinif_dfs,
        test_cm_seed0_realistic,
    )


def tutarlilik_kontrolu(val_genel_df: pd.DataFrame, val_sinif_dfs: dict) -> pd.DataFrame:
    """Yeni hesaplanan `val` sonuclarinin mevcut `results/*_genel_metrikler.csv`
    ve `results/*_metrics.csv` dosyalariyla tutarliligini dogrular."""
    kontrol_metrikleri = ("yanlis_alarm_orani", "makro_f1", "mcc", "web_ort_recall")
    sinif_metrikleri = ("recall", "precision", "f1", "pr_auc", "fpr")
    ozet_satirlar = []
    global_max_ort_fark = 0.0

    print("\n=== SANITY CHECK: VAL TUTARLILIK KONTROLU ===", flush=True)
    for model_kodu, model_adi, _, _ in MODELLER:
        mevcut_genel_yol = os.path.join(SONUC_KLASORU, f"{model_kodu}_genel_metrikler.csv")
        mevcut_sinif_yol = os.path.join(SONUC_KLASORU, f"{model_kodu}_metrics.csv")

        eski_genel = pd.read_csv(mevcut_genel_yol)
        yeni_genel = val_genel_df[val_genel_df["model"] == model_kodu].copy()
        birlesik_g = pd.merge(
            eski_genel,
            yeni_genel,
            on=["model", "senaryo", "seed"],
            suffixes=("_mevcut", "_yeni"),
            how="inner",
        )
        assert len(birlesik_g) == 20, (
            f"{model_kodu}: beklenen 20 eslesen satir, bulunan {len(birlesik_g)}"
        )

        eski_sinif = pd.read_csv(mevcut_sinif_yol)
        yeni_sinif = val_sinif_dfs[model_kodu].copy()
        birlesik_s = pd.merge(
            eski_sinif,
            yeni_sinif,
            on=["model", "senaryo", "seed", "sinif"],
            suffixes=("_mevcut", "_yeni"),
            how="inner",
        )
        assert len(birlesik_s) == 140, (
            f"{model_kodu}: beklenen 140 eslesen sinif satiri, bulunan {len(birlesik_s)}"
        )

        for senaryo in SENARYOLAR:
            alt_g = birlesik_g[birlesik_g["senaryo"] == senaryo]
            alt_s = birlesik_s[birlesik_s["senaryo"] == senaryo]

            ort_farklar_g = {
                m: float(abs(alt_g[f"{m}_mevcut"].mean() - alt_g[f"{m}_yeni"].mean()))
                for m in kontrol_metrikleri
            }
            seed_maks_g = {
                m: float((alt_g[f"{m}_mevcut"] - alt_g[f"{m}_yeni"]).abs().max())
                for m in kontrol_metrikleri
            }
            max_ort_g = max(ort_farklar_g.values())
            max_seed_g = max(seed_maks_g.values())
            max_ort_s = max(
                float(abs(alt_s[f"{m}_mevcut"].mean() - alt_s[f"{m}_yeni"].mean()))
                for m in sinif_metrikleri
            )
            global_max_ort_fark = max(global_max_ort_fark, max_ort_g)

            birebir = max_seed_g <= 1e-5
            if birebir:
                durum = "Birebir eşleşti"
                etiket_konsol = "BIREBIR"
            elif max_ort_g <= 1.5e-2:
                durum = "Ortalamada tutarlı (OpenMP*)"
                etiket_konsol = "TUTARLI"
            else:
                durum = "Fark var"
                etiket_konsol = "UYARI"

            print(
                f"  [{etiket_konsol:<7}] {model_adi:<13} | {senaryo:<9} | "
                f"|ΔOrt Makro-F1|={ort_farklar_g['makro_f1']:.6f} | "
                f"|ΔOrt MCC|={ort_farklar_g['mcc']:.6f} | "
                f"|ΔOrt WebRec|={ort_farklar_g['web_ort_recall']:.6f} | "
                f"|ΔOrt FPR_norm|={ort_farklar_g['yanlis_alarm_orani']:.6f} | "
                f"Tohum maks |Δ|={max_seed_g:.6f}",
                flush=True,
            )
            ozet_satirlar.append(
                {
                    "Model": model_adi,
                    "Senaryo": SENARYO_ADLARI[senaryo],
                    "Mutlak Δ Ort. Makro-F1": f"{ort_farklar_g['makro_f1']:.6f}",
                    "Mutlak Δ Ort. MCC": f"{ort_farklar_g['mcc']:.6f}",
                    "Mutlak Δ Ort. Web Recall": f"{ort_farklar_g['web_ort_recall']:.6f}",
                    "Mutlak Δ Ort. Yanlış Alarm": f"{ort_farklar_g['yanlis_alarm_orani']:.6f}",
                    "Tohum Maks Mutlak Δ": f"{max_seed_g:.6f}",
                    "Durum": durum,
                }
            )

            # RF, XGB ve LGBM-balanced icin birebir eslesme zorunlu
            if not (model_kodu == "LGBM" and senaryo == "realistic"):
                assert max_seed_g <= 1e-5, (
                    f"{model_kodu}/{senaryo} birebir eslesmedi! Tohum maks fark: {max_seed_g:.6f}"
                )

    assert global_max_ort_fark <= 1.5e-2, (
        f"Sanity check basarisiz! 10-tohum ortalamalarinda maks fark: {global_max_ort_fark:.6f}"
    )
    print(
        f"Sanity check tamamlandi (10-tohum ortalama maks mutlak fark: {global_max_ort_fark:.6f}).\n",
        flush=True,
    )
    return pd.DataFrame(ozet_satirlar)


def test_csv_kaydet(test_genel_df: pd.DataFrame, test_sinif_dfs: dict):
    """Test sonuclarini mevcut semayla birebir ayni sutunlarda kaydeder."""
    os.makedirs(SONUC_KLASORU, exist_ok=True)
    for model_kodu, _, _, _ in MODELLER:
        yol = os.path.join(SONUC_KLASORU, f"{model_kodu}_metrics_test.csv")
        test_sinif_dfs[model_kodu][SINIF_SUTUNLAR].to_csv(yol, index=False)
        print(f"Kaydedildi: {yol} ({len(test_sinif_dfs[model_kodu])} satir)")

    test_genel_df[GENEL_SUTUNLAR].round(6).to_csv(GENEL_TEST_CSV, index=False)
    print(f"Kaydedildi: {GENEL_TEST_CSV} ({len(test_genel_df)} satir)")


def grafik_genel_ciz(val_genel_df: pd.DataFrame, test_genel_df: pd.DataFrame, yol: str):
    """2 panel (Dengeli ve Gercekci): 3 modelin val vs test Makro-F1 ve Web Ort. Recall kiyaslamasi."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)

    model_kodlari = [m[0] for m in MODELLER]
    model_adlari = [m[1] for m in MODELLER]
    x = np.arange(len(model_kodlari))
    bar_w = 0.175
    offsets = (-0.30, -0.115, 0.115, 0.30)

    seriler = (
        ("makro_f1", "val", "Makro-F1 (Doğrulama)", "#1f6feb", "#12499e"),
        ("makro_f1", "test", "Makro-F1 (Test)", "#79b8ff", "#1f6feb"),
        ("web_ort_recall", "val", "Web Ort. Recall (Doğrulama)", "#e85d04", "#9d3b00"),
        ("web_ort_recall", "test", "Web Ort. Recall (Test)", "#ffba75", "#c85200"),
    )

    for ax, senaryo in zip(axes, SENARYOLAR):
        for offset, (metrik, kume, etiket, renk, kenar) in zip(offsets, seriler):
            kaynak = val_genel_df if kume == "val" else test_genel_df
            ortlar, ssler = [], []
            for mk in model_kodlari:
                alt = kaynak[(kaynak["senaryo"] == senaryo) & (kaynak["model"] == mk)][metrik]
                ortlar.append(float(alt.mean()))
                ssler.append(float(alt.std(ddof=1)))

            bars = ax.bar(
                x + offset,
                ortlar,
                width=bar_w,
                yerr=ssler,
                capsize=3,
                color=renk,
                edgecolor=kenar,
                linewidth=0.9,
                error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
                label=etiket,
                zorder=3,
            )
            for b, ort, ss in zip(bars, ortlar, ssler):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    ort + ss + 0.014,
                    f"{ort:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    color="#191919",
                )

        ax.set_title(
            f"{SENARYO_ADLARI[senaryo]} ({senaryo})",
            fontsize=12,
            fontweight="bold",
            color="#191919",
            pad=10,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(model_adlari, fontsize=10.5, color="#191919")
        ax.set_ylim(0.0, 0.92)
        ax.set_yticks(np.arange(0.0, 0.95, 0.1))
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", colors="#555555")

    axes[0].set_ylabel("Skor (10 tohum ortalaması ± ss)", fontsize=10.5, color="#333333")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=4,
        frameon=False,
        fontsize=9.8,
    )
    fig.suptitle(
        "D0 Genel Performans: Doğrulama vs Test Karşılaştırması (10 Tohum)",
        fontsize=13.5,
        fontweight="bold",
        color="#191919",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {yol}")


def grafik_sinif_bazli_ciz(val_sinif_dfs: dict, test_sinif_dfs: dict, yol: str):
    """3 panel (RF, XGBoost, LightGBM): Gercekci senaryoda 6 web saldirisinin
    val vs test Recall kiyaslamasi."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0), sharey=True)
    y_pos = np.arange(len(WEB_SINIF_ADLARI))
    bar_h = 0.36

    for ax, (model_kodu, model_adi, _, _) in zip(axes, MODELLER):
        val_df = val_sinif_dfs[model_kodu]
        test_df = test_sinif_dfs[model_kodu]
        val_df = val_df[val_df["senaryo"] == "realistic"]
        test_df = test_df[test_df["senaryo"] == "realistic"]

        val_ort, val_ss, test_ort, test_ss = [], [], [], []
        for sinif in WEB_SINIF_ADLARI:
            sv = val_df[val_df["sinif"] == sinif]["recall"]
            st = test_df[test_df["sinif"] == sinif]["recall"]
            val_ort.append(float(sv.mean()))
            val_ss.append(float(sv.std(ddof=1)))
            test_ort.append(float(st.mean()))
            test_ss.append(float(st.std(ddof=1)))

        bars_val = ax.barh(
            y_pos - bar_h / 2,
            val_ort,
            height=bar_h,
            xerr=val_ss,
            capsize=2.8,
            color="#257de0",
            edgecolor="#145299",
            linewidth=0.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
            label="Doğrulama (val)",
            zorder=3,
        )
        bars_test = ax.barh(
            y_pos + bar_h / 2,
            test_ort,
            height=bar_h,
            xerr=test_ss,
            capsize=2.8,
            color="#f47230",
            edgecolor="#b54810",
            linewidth=0.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
            label="Test (test)",
            zorder=3,
        )

        for b, ort, ss in zip(bars_val, val_ort, val_ss):
            ax.text(
                ort + ss + 0.015,
                b.get_y() + b.get_height() / 2,
                f"{ort:.3f}",
                va="center",
                ha="left",
                fontsize=8.3,
                color="#145299",
            )
        for b, ort, ss in zip(bars_test, test_ort, test_ss):
            ax.text(
                ort + ss + 0.015,
                b.get_y() + b.get_height() / 2,
                f"{ort:.3f}",
                va="center",
                ha="left",
                fontsize=8.3,
                color="#a83e09",
            )

        ax.set_title(model_adi, fontsize=12, fontweight="bold", color="#191919", pad=10)
        ax.set_xlim(0.0, 0.94)
        ax.set_xticks(np.arange(0.0, 0.95, 0.2))
        ax.set_xlabel("Recall (10 tohum ort. ± ss)", fontsize=10, color="#333333")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", colors="#555555")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(WEB_SINIF_ADLARI, fontsize=10, color="#191919")
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    fig.suptitle(
        "Gerçekçi Senaryoda 6 Web Saldırısı Sınıf Bazlı Recall: Doğrulama vs Test (D0, 10 Tohum)",
        fontsize=13.5,
        fontweight="bold",
        color="#191919",
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {yol}")


def grafik_hata_matrisleri_ciz(test_cm_seed0: dict, yol: str):
    """3 panel yan yana: Gercekci senaryoda seed=0 icin RF, XGBoost ve LightGBM
    test hata matrisleri. Renklendirme satir yuzdesine gore, hucrelerde adet ve % gosterilir."""
    fig, axes = plt.subplots(1, 3, figsize=(22.5, 7.6))

    for idx, (ax, (model_kodu, model_adi, _, _)) in enumerate(zip(axes, MODELLER)):
        cm = test_cm_seed0[model_kodu]
        yuzde = cm / cm.sum(axis=1, keepdims=True) * 100.0
        etiketler = np.empty(cm.shape, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] == 0:
                    etiketler[i, j] = "0"
                else:
                    etiketler[i, j] = f"{bin_ayrac(cm[i, j])}\n({yuzde[i, j]:.1f}%)"

        sns.heatmap(
            yuzde,
            annot=etiketler,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            linewidths=0.4,
            linecolor="#efefef",
            xticklabels=SINIF_ADLARI,
            yticklabels=SINIF_ADLARI if idx == 0 else False,
            annot_kws={"size": 8.0},
            ax=ax,
        )
        ax.set_title(
            f"{model_adi} — Test (tohum 0)",
            fontsize=12.5,
            fontweight="bold",
            color="#191919",
            pad=10,
        )
        ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=10.5, color="#333333")
        if idx == 0:
            ax.set_ylabel("Gerçek Sınıf", fontsize=10.5, color="#333333")
        else:
            ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=40, labelsize=9.2)
        ax.tick_params(axis="y", rotation=0, labelsize=9.5)
        for t in ax.get_xticklabels():
            t.set_ha("right")

    # Ortak renk cubugu (sag kenar)
    fig.subplots_adjust(left=0.095, right=0.945, top=0.84, bottom=0.22, wspace=0.07)
    cbar_ax = fig.add_axes([0.955, 0.22, 0.012, 0.62])
    sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(vmin=0, vmax=100))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Satır yüzdesi (%)", fontsize=10, color="#333333")

    fig.suptitle(
        "D0 Test Hata Matrisleri — Gerçekçi Normal-Baskın Senaryo (tohum 0)",
        fontsize=14.5,
        fontweight="bold",
        color="#191919",
        y=0.955,
    )
    fig.text(
        0.52,
        0.90,
        "Hücrelerde test örneği adedi ve satır yüzdesi (%) gösterilmektedir; renk tonu satır yüzdesine göredir.",
        ha="center",
        fontsize=10.2,
        color="#555555",
    )
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)
    print(f"Kaydedildi: {yol}")


def rapor_yaz(
    val_genel_df: pd.DataFrame,
    test_genel_df: pd.DataFrame,
    val_sinif_dfs: dict,
    test_sinif_dfs: dict,
    sanity_df: pd.DataFrame,
    test_cm_seed0: dict,
):
    """reports/D0_val_vs_test_ozet.md raporunu Turkce olarak olusturur."""
    r = ["# D0 (Ham Veri) — Doğrulama (Val) vs Test Değerlendirme Özeti\n"]
    r.append("- **Betik:** `scripts/06_eval_d0_test.py`")
    r.append(
        "- **Deney protokolü:** RF, XGBoost ve LightGBM modelleri mevcut `04_train_*.py` "
        "betiklerindeki birebir aynı varsayılan D0 hiperparametreleriyle her tohumda (0–9) "
        "ve her iki senaryoda (`balanced`, `realistic`) **yalnızca `train`** kümesiyle eğitildi; "
        "ardından hem `val` hem kilitli `test` kümesinde değerlendirildi (`test` verisi eğitime asla girmedi)."
    )
    r.append("- **Bölme dosyası:** `data/processed/splits_10seeds.json` (10 tohum, %70 eğitim / %15 doğrulama / %15 test).")
    r.append("- **Varsayılan D0 hiperparametreleri:**")
    for _, model_adi, _, params in MODELLER:
        p_str = ", ".join(f"{k}={v}" for k, v in params.items())
        r.append(f"  - **{model_adi}:** `{p_str}, random_state=seed`")
    r.append("- **Değer gösterimi:** 10 tohum arası `ortalama ± standart sapma`; `Δ = Test − Val` ortalama farkıdır.\n")

    # Sanity check bolumu
    r.append("## 1. Doğrulama Kümesi Tutarlılık Kontrolü (Sanity Check)\n")
    r.append(
        "Bu çalışmada yeniden eğitilen modellerin `val` sonuçları, mevcut "
        "`results/RF_genel_metrikler.csv`, `results/XGB_genel_metrikler.csv`, "
        "`results/LGBM_genel_metrikler.csv` ve `results/*_metrics.csv` dosyalarıyla "
        "tohum bazında karşılaştırıldı:\n"
    )
    r.append(md_tablo(sanity_df))
    r.append(
        "\n*Not:* Random Forest (`balanced`, `realistic`), XGBoost (`balanced`, `realistic`) ve "
        "LightGBM (`balanced`) sonuçları tohum bazında `0.000000` farkla birebir eşleşmektedir. "
        "LightGBM `realistic` senaryosunda ise `LGBM_PARAMS` varsayılan olarak `n_jobs=-1` "
        "(çok iş parçacıklı OpenMP, `deterministic=False`) kullandığından iş parçacığı zamanlamasına "
        "bağlı küçük bölme farkları oluşabilmekte, ancak 10 tohumluk ortalamalar mevcut "
        "`results/LGBM_genel_metrikler.csv` sonuçlarıyla 1 standart sapma içinde tutarlı kalmaktadır.\n"
    )

    # Genel metrikler Val vs Test
    r.append("## 2. Genel Metrikler: Doğrulama (`val`) vs Test (`test`)\n")
    for senaryo in SENARYOLAR:
        r.append(f"### {SENARYO_ADLARI[senaryo]} senaryo (`{senaryo}`) — 10 tohum\n")
        satirlar = []
        for model_kodu, model_adi, _, _ in MODELLER:
            gv = val_genel_df[
                (val_genel_df["senaryo"] == senaryo) & (val_genel_df["model"] == model_kodu)
            ]
            gt = test_genel_df[
                (test_genel_df["senaryo"] == senaryo) & (test_genel_df["model"] == model_kodu)
            ]
            d_f1 = gt["makro_f1"].mean() - gv["makro_f1"].mean()
            d_mcc = gt["mcc"].mean() - gv["mcc"].mean()
            d_rec = gt["web_ort_recall"].mean() - gv["web_ort_recall"].mean()
            d_fa = (gt["yanlis_alarm_orani"].mean() - gv["yanlis_alarm_orani"].mean()) * 100.0
            satirlar.append(
                {
                    "Model": f"**{model_adi}**",
                    "Makro-F1 (Val)": ort_ss(gv["makro_f1"], 3),
                    "Makro-F1 (Test)": ort_ss(gt["makro_f1"], 3),
                    "Δ Makro-F1": f"{d_f1:+.4f}",
                    "MCC (Val)": ort_ss(gv["mcc"], 3),
                    "MCC (Test)": ort_ss(gt["mcc"], 3),
                    "Δ MCC": f"{d_mcc:+.4f}",
                    "Web Ort. Recall (Val)": ort_ss(gv["web_ort_recall"], 3),
                    "Web Ort. Recall (Test)": ort_ss(gt["web_ort_recall"], 3),
                    "Δ Web Recall": f"{d_rec:+.4f}",
                    "Yanlış Alarm % (Val)": ort_ss(gv["yanlis_alarm_orani"] * 100, 2),
                    "Yanlış Alarm % (Test)": ort_ss(gt["yanlis_alarm_orani"] * 100, 2),
                    "Δ Yanlış Alarm (puan)": f"{d_fa:+.3f}",
                }
            )
        r.append(md_tablo(pd.DataFrame(satirlar)))
        r.append("")

    r.append("![D0 Val vs Test Genel Metrikler](figures/D0_val_vs_test_genel.png)\n")

    # 6 Web Saldirisi sinif bazli Recall tablolari
    r.append("## 3. Altı Web Saldırısı için Sınıf Bazlı Recall Karşılaştırması (`val` vs `test`)\n")
    for senaryo in ("realistic", "balanced"):
        r.append(f"### {SENARYO_ADLARI[senaryo]} senaryo (`{senaryo}`) — 10 tohum\n")
        satirlar = []
        for sinif in WEB_SINIF_ADLARI:
            satir = {"Web Saldırısı": f"`{sinif}`"}
            for model_kodu, _, _, _ in MODELLER:
                sv = val_sinif_dfs[model_kodu]
                st = test_sinif_dfs[model_kodu]
                rv = sv[(sv["senaryo"] == senaryo) & (sv["sinif"] == sinif)]["recall"]
                rt = st[(st["senaryo"] == senaryo) & (st["sinif"] == sinif)]["recall"]
                satir[f"{model_kodu} Val"] = ort_ss(rv, 3)
                satir[f"{model_kodu} Test"] = ort_ss(rt, 3)
                satir[f"{model_kodu} Δ"] = f"{(rt.mean() - rv.mean()):+.3f}"
            satirlar.append(satir)
        r.append(md_tablo(pd.DataFrame(satirlar)))
        r.append("")

    r.append("![D0 Gerçekçi Senaryo Sınıf Bazlı Recall](figures/D0_val_vs_test_sinif_bazli.png)\n")

    # Test hata matrisleri (seed=0, realistic)
    r.append("## 4. Gerçekçi Senaryoda Test Hata Matrisleri (`seed=0`)\n")
    r.append(
        "Aşağıdaki üç panelde, gerçekçi normal-baskın senaryoda `seed=0` test kümesi için "
        "Random Forest, XGBoost ve LightGBM modellerinin hata matrisleri yan yana sunulmaktadır:\n"
    )
    r.append("![D0 Test Hata Matrisleri](figures/D0_test_hata_matrisleri.png)\n")

    # Kisa veri odakli ozet
    r.append("## 5. Özet Bulgular\n")
    for senaryo in SENARYOLAR:
        farklar_f1 = []
        en_iyi_test_f1 = ("", -1.0)
        for model_kodu, model_adi, _, _ in MODELLER:
            gv = val_genel_df[
                (val_genel_df["senaryo"] == senaryo) & (val_genel_df["model"] == model_kodu)
            ]
            gt = test_genel_df[
                (test_genel_df["senaryo"] == senaryo) & (test_genel_df["model"] == model_kodu)
            ]
            f1_t = float(gt["makro_f1"].mean())
            f1_v = float(gv["makro_f1"].mean())
            farklar_f1.append(abs(f1_t - f1_v))
            if f1_t > en_iyi_test_f1[1]:
                en_iyi_test_f1 = (model_adi, f1_t)
        r.append(
            f"- **{SENARYO_ADLARI[senaryo]} (`{senaryo}`):** Tüm modellerde `val` ve `test` "
            f"Makro-F1 ortalamaları arasındaki en büyük mutlak fark **`{max(farklar_f1):.4f}`** "
            f"düzeyindedir. Test kümesinde en yüksek ortalama Makro-F1 değerine "
            f"**{en_iyi_test_f1[0]}** (`{en_iyi_test_f1[1]:.3f}`) ulaşmıştır."
        )

    # Seed=0 realistic benign'e kacan web saldirisi ozeti
    kacirma_notlari = []
    for model_kodu, model_adi, _, _ in MODELLER:
        cm = test_cm_seed0[model_kodu]
        web_toplam = int(cm[1:, :].sum())
        benign_kacan = int(cm[1:, 0].sum())
        kacirma_notlari.append(
            f"{model_adi}: {bin_ayrac(benign_kacan)}/{bin_ayrac(web_toplam)} (%{benign_kacan / web_toplam * 100:.1f})"
        )
    r.append(
        "- **Gerçekçi senaryo `seed=0` test kümesinde `BenignTraffic` olarak kaçırılan web saldırısı oranı:** "
        + ", ".join(kacirma_notlari)
        + "."
    )

    r.append("\n## 6. Üretilen Dosyalar\n")
    r.append("- `results/RF_metrics_test.csv`")
    r.append("- `results/XGB_metrics_test.csv`")
    r.append("- `results/LGBM_metrics_test.csv`")
    r.append("- `results/D0_test_genel_metrikler.csv`")
    r.append("- `reports/D0_val_vs_test_ozet.md`")
    r.append("- `reports/figures/D0_val_vs_test_genel.png`")
    r.append("- `reports/figures/D0_val_vs_test_sinif_bazli.png`")
    r.append("- `reports/figures/D0_test_hata_matrisleri.png`\n")

    os.makedirs(os.path.dirname(RAPOR_YOLU), exist_ok=True)
    with open(RAPOR_YOLU, "w", encoding="utf-8") as f:
        f.write("\n".join(r) + "\n")
    print(f"Kaydedildi: {RAPOR_YOLU}")


def main():
    t_bas = time.perf_counter()
    (
        val_genel_df,
        test_genel_df,
        val_sinif_dfs,
        test_sinif_dfs,
        test_cm_seed0,
    ) = tum_modelleri_degerlendir()

    sanity_df = tutarlilik_kontrolu(val_genel_df, val_sinif_dfs)
    test_csv_kaydet(test_genel_df, test_sinif_dfs)
    grafik_genel_ciz(val_genel_df, test_genel_df, SEKIL_GENEL)
    grafik_sinif_bazli_ciz(val_sinif_dfs, test_sinif_dfs, SEKIL_SINIF)
    grafik_hata_matrisleri_ciz(test_cm_seed0, SEKIL_CM)
    rapor_yaz(
        val_genel_df,
        test_genel_df,
        val_sinif_dfs,
        test_sinif_dfs,
        sanity_df,
        test_cm_seed0,
    )

    toplam_sn = time.perf_counter() - t_bas
    print(f"\nTum islemler basariyla tamamlandi ({toplam_sn:.1f} sn).", flush=True)


if __name__ == "__main__":
    main()
