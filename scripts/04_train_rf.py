"""
04_train_rf.py
Faz 1 (D0 - Ham Veri) Random Forest egitimi, degerlendirmesi ve
Turkce Hata Matrisi (Confusion Matrix) cizimi.

Kullanim:
  # Gercek veri ve 10-seed bolme ile (2. hafta):
  python scripts/04_train_rf.py --senaryo balanced
  python scripts/04_train_rf.py --senaryo realistic

  # Kodun calistigini simdiden test etmek icin (smoke test):
  python scripts/04_train_rf.py --smoke-test
"""

import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from metrics import LABEL_MAP, SINIF_IDLERI, evaluate_and_save

SINIF_ADLARI = [LABEL_MAP[i] for i in SINIF_IDLERI]
TERS_ETIKET = {v: k for k, v in LABEL_MAP.items()}


def plot_confusion_matrix(y_true, y_pred, baslik: str, kayit_yolu: str):
    """Turkce etiketli Hata Matrisi (Confusion Matrix) cizer ve kaydeder."""
    cm = confusion_matrix(y_true, y_pred, labels=SINIF_IDLERI)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SINIF_ADLARI,
        yticklabels=SINIF_ADLARI,
    )
    plt.title(baslik)
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    os.makedirs(os.path.dirname(kayit_yolu), exist_ok=True)
    plt.savefig(kayit_yolu, dpi=300)
    plt.close()


def run_smoke_test():
    """Gercek bolme dosyalari gelmeden hattin calistigini dogrular."""
    ham_yol = os.path.join("data", "processed", "raw_filtered.parquet")
    print(f"[SMOKE TEST] Yukleniyor: {ham_yol}")
    df = pd.read_parquet(ham_yol)

    # Hizli test icin her siniftan en fazla 500 satir al
    parcalar = [
        grup.sample(min(len(grup), 500), random_state=42)
        for _, grup in df.groupby("label")
    ]
    df = pd.concat(parcalar, ignore_index=True)

    X = df.drop(columns=["label"])
    y = df["label"].map(TERS_ETIKET).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)

    sonuc_df = evaluate_and_save(
        y_test,
        y_pred,
        y_proba,
        model="RF_SMOKE",
        senaryo="smoke_test",
        seed=42,
        save_csv=False,
    )
    print("\n=== SMOKE TEST SONUCU ===")
    print(sonuc_df.to_string(index=False))


def run_full_experiment(senaryo: str):
    """Sozlesmeye uygun 10-seed D0 Random Forest deneyi."""
    veri_yolu = os.path.join("data", "processed", f"{senaryo}_clean.parquet")
    split_yolu = os.path.join("data", "processed", "splits_10seeds.json")

    df = pd.read_parquet(veri_yolu)
    with open(split_yolu, "r", encoding="utf-8") as f:
        splits = json.load(f)

    X = df.drop(columns=["label"])
    y = df["label"].values

    for seed_str, idx_dict in splits[senaryo].items():
        seed = int(seed_str)
        train_idx = idx_dict["train"]
        test_idx = idx_dict["test"]

        clf = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1
        )
        clf.fit(X.iloc[train_idx], y[train_idx])

        y_pred = clf.predict(X.iloc[test_idx])
        y_proba = clf.predict_proba(X.iloc[test_idx])

        evaluate_and_save(
            y[test_idx],
            y_pred,
            y_proba,
            model="RF",
            senaryo=senaryo,
            seed=seed,
            save_csv=True,
        )
        print(f"Tamamlandi -> Senaryo: {senaryo} | Seed: {seed}")

    # Son seed icin ornek Hata Matrisi kaydet
    cm_yolu = os.path.join("results", f"RF_{senaryo}_cm.png")
    plot_confusion_matrix(
        y[test_idx],
        y_pred,
        baslik=f"Random Forest Hata Matrisi ({senaryo} - D0)",
        kayit_yolu=cm_yolu,
    )
    print(f"Hata matrisi kaydedildi: {cm_yolu}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--senaryo",
        choices=["balanced", "realistic"],
        default="balanced",
        help="Calistirilacak senaryo adi",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Ham veriden kucuk orneklemle hizli test yapar",
    )
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
    else:
        run_full_experiment(args.senaryo)