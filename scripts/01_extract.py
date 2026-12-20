"""
01_extract.py
CICIoT2023 ham CSV dosyalarindan (169 parca, 46.6M satir) yalnizca
hedef 6 web saldirisi ve BenignTraffic satirlarini ayiklayip
data/processed/raw_filtered.parquet olarak kaydeder.
"""

import os
import pandas as pd
import kagglehub

HEDEF_SINIFLAR = {
    "Uploading_Attack",
    "Backdoor_Malware",
    "XSS",
    "SqlInjection",
    "CommandInjection",
    "BrowserHijacking",
    "BenignTraffic",
}

CIKTI_YOLU = os.path.join("data", "processed", "raw_filtered.parquet")


def main():
    path = kagglehub.dataset_download("madhavmalhotra/unb-cic-iot-dataset")
    csv_files = sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(path)
        for f in files
        if f.endswith(".csv")
    )

    toplam_satir = 0
    parcalar = []

    for i, dosya in enumerate(csv_files, 1):
        df = pd.read_csv(dosya)
        toplam_satir += len(df)
        filtreli = df[df["label"].isin(HEDEF_SINIFLAR)]
        if not filtreli.empty:
            parcalar.append(filtreli)
        if i % 30 == 0 or i == len(csv_files):
            print(f"Islenen dosya: {i}/{len(csv_files)}")

    sonuc_df = pd.concat(parcalar, ignore_index=True)
    os.makedirs(os.path.dirname(CIKTI_YOLU), exist_ok=True)
    sonuc_df.to_parquet(CIKTI_YOLU, index=False, compression="snappy")

    print(f"Toplam taranan satir: {toplam_satir:,}")
    print(sonuc_df["label"].value_counts())
    print(f"Kaydedildi: {CIKTI_YOLU}")


if __name__ == "__main__":
    main()