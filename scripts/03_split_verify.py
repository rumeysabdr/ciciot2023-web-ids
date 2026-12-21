"""
03_split_verify.py
Ozge'nin temizledigi clean_all.parquet dosyasindan iki Normal trafik
senaryosu uretir, 10 tohumlu katmanli %70 / %15 / %15 bolmeyi kaydeder,
sizinti testini (kesisim = 0) calistirir ve veri envanteri raporunu yazar.

Girdi:
  data/processed/clean_all.parquet      (02_clean.py ciktisi, label 0-6)
  data/processed/cleaning_stats.csv     (02_clean.py ciktisi, rapora eklenir)

Cikti:
  data/processed/balanced_clean.parquet
  data/processed/realistic_clean.parquet
  data/processed/splits_10seeds.json    -> splits[senaryo][seed]["train"|"val"|"test"]
  results/split_leakage_check.csv
  reports/figures/sinif_dagilimi.png
  reports/data_inventory_report.md

Kullanim (repo ana klasorunden):
  python scripts/03_split_verify.py
  python scripts/03_split_verify.py --gercekci-oran 10

Not: Bolme indeksleri, senaryo parquet dosyasindaki satir SIRASINA (iloc)
gore yazilir. Senaryo dosyalari bu betik disinda yeniden uretilmemeli veya
siralanmamalidir; aksi halde indeksler yanlis satirlari gosterir.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from metrics import LABEL_MAP

GIRDI_YOLU = os.path.join("data", "processed", "clean_all.parquet")
ISTAT_YOLU = os.path.join("data", "processed", "cleaning_stats.csv")
CIKTI_KLASORU = os.path.join("data", "processed")
SPLIT_YOLU = os.path.join(CIKTI_KLASORU, "splits_10seeds.json")
SIZINTI_CSV = os.path.join("results", "split_leakage_check.csv")
SEKIL_YOLU = os.path.join("reports", "figures", "sinif_dagilimi.png")
RAPOR_YOLU = os.path.join("reports", "data_inventory_report.md")

ETIKET = "label"
BENIGN_ID = 0
SEEDS = list(range(10))          # 10 sabit bolme tohumu: 0..9 (referans tohum = 0)
ORNEKLEME_SEED = 42              # Benign orneklemesi ve satir karistirma icin tek sabit tohum
TRAIN_ORAN, VAL_ORAN, TEST_ORAN = 0.70, 0.15, 0.15

SENARYO_ADLARI = {
    "balanced": "Dengeli Normal",
    "realistic": "Gerçekçi Normal-Baskın",
}


# --------------------------------------------------------------------------
# Yardimci fonksiyonlar
# --------------------------------------------------------------------------
def dosya_sha256(yol: str) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def satir_ozetleri(X: pd.DataFrame) -> np.ndarray:
    """Her satirin oznitelik vektoru icin 64 bitlik ozet (hash) dondurur.
    -0.0 ile 0.0 ayni sayildigi icin once +0.0 eklenir."""
    return pd.util.hash_pandas_object(X + 0.0, index=False).to_numpy()


def senaryo_olustur(df: pd.DataFrame, benign_sirali: pd.DataFrame, n_benign: int) -> pd.DataFrame:
    """Tum web saldirilari + ilk n_benign Benign satiri. Benign satirlari tek bir
    sabit karistirmadan alindigi icin dengeli senaryonun Benign'i gercekci
    senaryonun Benign'inin alt kumesidir."""
    web = df[df[ETIKET] != BENIGN_ID]
    birlesik = pd.concat([web, benign_sirali.iloc[:n_benign]], ignore_index=True)
    return birlesik.sample(frac=1.0, random_state=ORNEKLEME_SEED).reset_index(drop=True)


def bolme_uret(y: np.ndarray, seed: int) -> dict:
    """Katmanli %70 / %15 / %15 bolme. Indeksler satir sirasidir (iloc)."""
    idx = np.arange(len(y))
    tr, gecici = train_test_split(
        idx, test_size=VAL_ORAN + TEST_ORAN, stratify=y, random_state=seed
    )
    va, te = train_test_split(
        gecici,
        test_size=TEST_ORAN / (VAL_ORAN + TEST_ORAN),
        stratify=y[gecici],
        random_state=seed,
    )
    return {k: sorted(int(i) for i in v) for k, v in (("train", tr), ("val", va), ("test", te))}


def sizinti_kontrol(ozet: np.ndarray, bolme: dict, n: int) -> dict:
    tr, va, te = (np.asarray(bolme[k]) for k in ("train", "val", "test"))
    s_tr, s_va, s_te = set(tr), set(va), set(te)
    h_tr, h_va, h_te = set(ozet[tr]), set(ozet[va]), set(ozet[te])
    sonuc = {
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "indeks_kesisim": len(s_tr & s_va) + len(s_tr & s_te) + len(s_va & s_te),
        "kapsam_tam": (len(s_tr | s_va | s_te) == n) and (len(tr) + len(va) + len(te) == n),
        "ozet_kesisim_train_val": len(h_tr & h_va),
        "ozet_kesisim_train_test": len(h_tr & h_te),
        "ozet_kesisim_val_test": len(h_va & h_te),
    }
    sonuc["gecti"] = (
        sonuc["indeks_kesisim"] == 0
        and sonuc["kapsam_tam"]
        and sonuc["ozet_kesisim_train_val"] == 0
        and sonuc["ozet_kesisim_train_test"] == 0
        and sonuc["ozet_kesisim_val_test"] == 0
    )
    return sonuc


def md_tablo(df: pd.DataFrame) -> str:
    """tabulate gerektirmeden basit Markdown tablosu."""
    def hucre(v):
        if isinstance(v, (int, np.integer)):
            return f"{int(v):,}".replace(",", ".")
        return str(v)

    basliklar = [str(c) for c in df.columns]
    satirlar = ["| " + " | ".join(basliklar) + " |", "|" + "|".join([" --- "] * len(basliklar)) + "|"]
    for _, r in df.iterrows():
        satirlar.append("| " + " | ".join(hucre(v) for v in r.tolist()) + " |")
    return "\n".join(satirlar)


def bin_ayrac(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


# --------------------------------------------------------------------------
# Grafik
# --------------------------------------------------------------------------
def sinif_grafigi(senaryolar: dict, yol: str):
    mavi, gri, metin, ikincil = "#257de0", "#9c9c9c", "#191919", "#666666"
    siniflar = [LABEL_MAP[i] for i in sorted(LABEL_MAP)]

    fig, eksenler = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (anahtar, veri) in zip(eksenler, senaryolar.items()):
        sayilar = veri[ETIKET].value_counts().reindex(sorted(LABEL_MAP), fill_value=0).to_numpy()
        renkler = [gri if i == BENIGN_ID else mavi for i in sorted(LABEL_MAP)]
        konum = np.arange(len(siniflar))[::-1]
        ax.barh(konum, sayilar, color=renkler, height=0.6, edgecolor="white", linewidth=1)
        ust = sayilar.max()
        for k, s in zip(konum, sayilar):
            ax.text(s + ust * 0.01, k, bin_ayrac(s), va="center", fontsize=9, color=metin)
        ax.set_yticks(konum)
        ax.set_yticklabels(siniflar, fontsize=9, color=metin)
        ax.set_xlim(0, ust * 1.18)
        ax.set_title(
            f"{SENARYO_ADLARI[anahtar]} senaryo (toplam {bin_ayrac(len(veri))} satır)",
            fontsize=11, color=metin, loc="left",
        )
        ax.set_xlabel("Satır sayısı", color=ikincil)
        ax.tick_params(axis="x", colors=ikincil, labelsize=8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: bin_ayrac(v)))
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for kenar in ("top", "right"):
            ax.spines[kenar].set_visible(False)
        for kenar in ("left", "bottom"):
            ax.spines[kenar].set_color("#cccccc")

    from matplotlib.patches import Patch
    fig.legend(
        handles=[Patch(color=gri, label="Normal trafik"), Patch(color=mavi, label="Web saldırısı")],
        loc="upper right", frameon=False, ncol=2, fontsize=9,
    )
    fig.suptitle("Senaryolara göre sınıf dağılımı", x=0.01, ha="left", fontsize=13, color=metin)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    fig.savefig(yol, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Ana akis
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gercekci-oran", type=float, default=10.0,
        help="Gercekci senaryoda Benign sayisi = web saldirilari toplami x bu oran (varsayilan 10)",
    )
    parser.add_argument(
        "--dengeli-oran", type=float, default=1.0,
        help="Dengeli senaryoda Benign sayisi = web saldirilari toplami x bu oran (varsayilan 1)",
    )
    args = parser.parse_args()

    print(f"Yukleniyor: {GIRDI_YOLU}")
    df = pd.read_parquet(GIRDI_YOLU)
    girdi_sha = dosya_sha256(GIRDI_YOLU)

    # ---- Girdi kontrolleri -------------------------------------------------
    if ETIKET not in df.columns:
        sys.exit(f"HATA: '{ETIKET}' sutunu bulunamadi.")
    etiketler = set(df[ETIKET].unique().tolist())
    if etiketler != set(LABEL_MAP):
        sys.exit(f"HATA: Etiketler 0-6 olmali, bulunan: {sorted(etiketler)}")
    df[ETIKET] = df[ETIKET].astype("int64")
    oznitelikler = [c for c in df.columns if c != ETIKET]
    ozet_tum = satir_ozetleri(df[oznitelikler])
    tekrar = int(len(ozet_tum) - len(np.unique(ozet_tum)))
    if tekrar > 0:
        sys.exit(
            f"HATA: clean_all.parquet icinde ayni oznitelik vektorune sahip {tekrar} satir var. "
            "Sizinti testi anlamli olmaz; once 02_clean.py ciktisini kontrol edin."
        )

    n_web = int((df[ETIKET] != BENIGN_ID).sum())
    n_benign_mevcut = int((df[ETIKET] == BENIGN_ID).sum())
    hedef = {
        "balanced": int(round(n_web * args.dengeli_oran)),
        "realistic": int(round(n_web * args.gercekci_oran)),
    }
    for k, v in hedef.items():
        if v > n_benign_mevcut:
            print(f"UYARI: {k} icin {v} Benign istendi, {n_benign_mevcut} mevcut; tamami kullaniliyor.")
            hedef[k] = n_benign_mevcut

    benign_sirali = df[df[ETIKET] == BENIGN_ID].sample(frac=1.0, random_state=ORNEKLEME_SEED)

    # ---- Senaryolar, bolmeler ve sizinti testi -------------------------------
    senaryolar, tum_bolmeler, sizinti_satirlari, bolme_sayilari = {}, {}, [], []
    for anahtar in ("balanced", "realistic"):
        veri = senaryo_olustur(df, benign_sirali, hedef[anahtar])
        senaryolar[anahtar] = veri
        yol = os.path.join(CIKTI_KLASORU, f"{anahtar}_clean.parquet")
        veri.to_parquet(yol, index=False)
        print(f"Kaydedildi: {yol} ({len(veri):,} satir)")

        y = veri[ETIKET].to_numpy()
        ozet = satir_ozetleri(veri[oznitelikler])
        tum_bolmeler[anahtar] = {}
        for seed in SEEDS:
            bolme = bolme_uret(y, seed)
            tum_bolmeler[anahtar][str(seed)] = bolme
            sonuc = sizinti_kontrol(ozet, bolme, len(veri))
            sizinti_satirlari.append({"senaryo": anahtar, "seed": seed, **sonuc})
            for kume in ("train", "val", "test"):
                sayac = pd.Series(y[bolme[kume]]).value_counts()
                for sinif_id in sorted(LABEL_MAP):
                    bolme_sayilari.append({
                        "senaryo": anahtar, "seed": seed, "kume": kume,
                        "sinif_id": sinif_id, "sayi": int(sayac.get(sinif_id, 0)),
                    })

    with open(SPLIT_YOLU, "w", encoding="utf-8") as f:
        json.dump(tum_bolmeler, f, separators=(",", ":"))
    print(f"Kaydedildi: {SPLIT_YOLU}")

    sizinti_df = pd.DataFrame(sizinti_satirlari)
    os.makedirs(os.path.dirname(SIZINTI_CSV), exist_ok=True)
    sizinti_df.to_csv(SIZINTI_CSV, index=False)
    tumu_gecti = bool(sizinti_df["gecti"].all())
    print(f"Sizinti testi: {'GECTI' if tumu_gecti else 'BASARISIZ'} ({int(sizinti_df['gecti'].sum())}/{len(sizinti_df)})")

    sinif_grafigi(senaryolar, SEKIL_YOLU)
    print(f"Kaydedildi: {SEKIL_YOLU}")

    rapor_yaz(df, oznitelikler, senaryolar, hedef, args, pd.DataFrame(bolme_sayilari),
              sizinti_df, tumu_gecti, girdi_sha)
    print(f"Kaydedildi: {RAPOR_YOLU}")

    if not tumu_gecti:
        sys.exit("HATA: En az bir bolmede sizinti bulundu. Ayrintilar: " + SIZINTI_CSV)


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------
def rapor_yaz(df, oznitelikler, senaryolar, hedef, args, sayilar, sizinti_df, tumu_gecti, girdi_sha):
    ad = {i: LABEL_MAP[i] for i in LABEL_MAP}
    r = []
    r.append("# Veri Envanteri ve Bölme Raporu\n")
    r.append(f"- **Üretim tarihi:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    r.append("- **Üreten betik:** `scripts/03_split_verify.py`")
    r.append(f"- **Girdi:** `{GIRDI_YOLU.replace(os.sep, '/')}`")
    r.append(f"- **Girdi SHA-256:** `{girdi_sha}`")
    r.append(f"- **Satır × sütun:** {bin_ayrac(len(df))} × {df.shape[1]} "
             f"({len(oznitelikler)} öznitelik + `{ETIKET}`)")
    r.append(f"- **Bölme tohumları:** {', '.join(map(str, SEEDS))} (referans tohum: {SEEDS[0]})")
    r.append(f"- **Benign örnekleme tohumu:** {ORNEKLEME_SEED}\n")

    # 1. Temizlik
    r.append("## 1. Veri temizliği (02_clean.py)\n")
    if os.path.exists(ISTAT_YOLU):
        istat = pd.read_csv(ISTAT_YOLU)
        r.append(md_tablo(istat))
    else:
        r.append(f"_`{ISTAT_YOLU}` bulunamadı; temizlik tablosu eklenmedi._")
    r.append("\nBu betik girdi dosyasını yeniden denetledi: aynı öznitelik vektörüne sahip satır "
             "sayısı **0** (bölme ve sızıntı testi için ön koşul).\n")

    # 2. Oznitelikler
    r.append("## 2. Öznitelikler ve etiketler\n")
    r.append(f"{len(oznitelikler)} sayısal öznitelik: " + ", ".join(f"`{c}`" for c in oznitelikler) + "\n")
    r.append(md_tablo(pd.DataFrame({
        "Etiket ID": list(ad.keys()),
        "Sınıf": [f"`{v}`" for v in ad.values()],
        "clean_all satır sayısı": [int((df[ETIKET] == i).sum()) for i in ad],
    })))
    r.append("")

    # 3. Senaryolar
    r.append("## 3. Normal trafik senaryoları\n")
    n_web = int((df[ETIKET] != BENIGN_ID).sum())
    r.append(f"- **Dengeli Normal (`balanced`):** Benign = web saldırıları toplamı × {args.dengeli_oran:g} "
             f"= {bin_ayrac(hedef['balanced'])}")
    r.append(f"- **Gerçekçi Normal-Baskın (`realistic`):** Benign = web saldırıları toplamı × {args.gercekci_oran:g} "
             f"= {bin_ayrac(hedef['realistic'])}")
    r.append(f"- Web saldırılarının tamamı ({bin_ayrac(n_web)} satır) iki senaryoda da yer alır. Benign satırları "
             f"tek bir sabit karıştırmadan (tohum {ORNEKLEME_SEED}) sırayla alındığı için dengeli senaryonun "
             "Benign satırları, gerçekçi senaryonunkilerin alt kümesidir.\n")
    tablo = pd.DataFrame({"Sınıf": [f"`{v}`" for v in ad.values()]})
    for k, veri in senaryolar.items():
        tablo[SENARYO_ADLARI[k]] = [int((veri[ETIKET] == i).sum()) for i in ad]
    toplam = {"Sınıf": "**Toplam**"}
    for k, veri in senaryolar.items():
        toplam[SENARYO_ADLARI[k]] = int(len(veri))
    tablo = pd.concat([tablo, pd.DataFrame([toplam])], ignore_index=True)
    r.append(md_tablo(tablo))
    r.append(f"\n![Senaryolara göre sınıf dağılımı](figures/{os.path.basename(SEKIL_YOLU)})\n")

    # 4. Bolme
    r.append("## 4. Katmanlı %70 / %15 / %15 bölme\n")
    r.append("Bölme indeksleri `data/processed/splits_10seeds.json` dosyasındadır. Yapı: "
             "`splits[senaryo][seed][\"train\" | \"val\" | \"test\"]`. İndeksler senaryo parquet "
             "dosyasındaki satır sırasını (`iloc`) gösterir.\n")
    r.append("> **Kural:** `test` kümesi kilitlidir. Faz 1–3 boyunca tüm sonuçlar `val` kümesinde "
             "raporlanır; `test` yalnızca nihai değerlendirmede bir kez kullanılır.\n")
    for k in senaryolar:
        alt = sayilar[(sayilar["senaryo"] == k)]
        ref = alt[alt["seed"] == SEEDS[0]].pivot(index="sinif_id", columns="kume", values="sayi")
        aralik = alt.groupby(["sinif_id", "kume"])["sayi"].agg(["min", "max"]).unstack("kume")
        t = pd.DataFrame({"Sınıf": [f"`{ad[i]}`" for i in ref.index]})
        for kume, baslik in (("train", "Eğitim"), ("val", "Doğrulama"), ("test", "Test")):
            t[f"{baslik} (tohum {SEEDS[0]})"] = ref[kume].to_numpy()
        for kume, baslik in (("val", "Doğrulama"), ("test", "Test")):
            mn, mx = aralik[("min", kume)].to_numpy(), aralik[("max", kume)].to_numpy()
            t[f"{baslik} min–maks (10 tohum)"] = [
                bin_ayrac(a) if a == b else f"{bin_ayrac(a)}–{bin_ayrac(b)}" for a, b in zip(mn, mx)
            ]
        r.append(f"### {SENARYO_ADLARI[k]} (`{k}`)\n")
        r.append(md_tablo(t))
        r.append("")

    # 5. Sizinti testi
    r.append("## 5. Otomatik sızıntı testi\n")
    durum = "✅ **GEÇTİ**" if tumu_gecti else "❌ **BAŞARISIZ**"
    r.append(f"Sonuç: {durum} — {int(sizinti_df['gecti'].sum())}/{len(sizinti_df)} bölmede "
             "eğitim, doğrulama ve test kümeleri arasında ne ortak satır indeksi ne de aynı öznitelik "
             "vektörü (64 bit satır özeti) var; üç küme birlikte senaryonun tamamını kapsıyor.\n")
    goster = sizinti_df.copy()
    goster["gecti"] = goster["gecti"].map({True: "evet", False: "HAYIR"})
    goster["kapsam_tam"] = goster["kapsam_tam"].map({True: "evet", False: "HAYIR"})
    goster.columns = ["Senaryo", "Tohum", "Eğitim", "Doğrulama", "Test", "İndeks kesişimi",
                      "Kapsam tam", "Özet ∩ eğitim–doğr.", "Özet ∩ eğitim–test", "Özet ∩ doğr.–test", "Geçti"]
    r.append(md_tablo(goster))
    r.append("")

    # 6. Gozlemler
    r.append("## 6. Veriyle ilgili gözlemler\n")
    ayni = []
    for i, a in enumerate(oznitelikler):
        for b in oznitelikler[i + 1:]:
            if df[a].equals(df[b]):
                ayni.append(f"`{a}` = `{b}`")
    if ayni:
        r.append("- **Birebir aynı sütun çiftleri:** " + ", ".join(ayni) +
                 ". Ağaç modellerini bozmaz, ancak TreeSHAP önemi bu çiftler arasında bölünebilir.")
    if "IAT" in df.columns:
        q = df.groupby(ETIKET)["IAT"].quantile([0.25, 0.5, 0.75]).unstack()
        r.append("- **IAT dağılımı:** Aşağıdaki tabloda sınıf bazında çeyreklikler var. Çok büyük IAT "
                 "değerleri sınıf bazında dar bantlarda toplanıyorsa bu, ölçüm zamanına bağlı bir "
                 "artefakt olabilir; TreeSHAP aşamasında IAT'nin baskınlığı bu açıdan ayrıca incelenmelidir.\n")
        r.append(md_tablo(pd.DataFrame({
            "Sınıf": [f"`{ad[i]}`" for i in q.index],
            "IAT %25": [f"{v:.6g}" for v in q[0.25]],
            "IAT medyan": [f"{v:.10g}" for v in q[0.5]],
            "IAT %75": [f"{v:.10g}" for v in q[0.75]],
        })))
    r.append("\n- **Bölme türü sınırı:** Kullanılan CSV sürümünde zaman damgası, oturum, IP veya port "
             "sütunu bulunmadığından yalnızca rastgele katmanlı bölme uygulanabilmiştir; kronolojik veya "
             "oturum temelli zorlayıcı test düzeni kurulamamıştır (Öneri, Bölüm 2.4).")

    os.makedirs(os.path.dirname(RAPOR_YOLU), exist_ok=True)
    with open(RAPOR_YOLU, "w", encoding="utf-8") as f:
        f.write("\n".join(r) + "\n")


if __name__ == "__main__":
    main()
