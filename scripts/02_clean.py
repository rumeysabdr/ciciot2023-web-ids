import os
import numpy as np
import pandas as pd

# Dosya yolları (Göreceli yollar - ekip standardı)
INPUT_PATH = "data/processed/raw_filtered.parquet"
OUTPUT_DATA_PATH = "data/processed/clean_all.parquet"
OUTPUT_STATS_PATH = "results/cleaning_stats.csv"

# Sabit etiket haritası (0-6)
LABEL_MAP = {
    "BenignTraffic": 0,
    "Uploading_Attack": 1,
    "Backdoor_Malware": 2,
    "XSS": 3,
    "SqlInjection": 4,
    "CommandInjection": 5,
    "BrowserHijacking": 6,
}


def main():
    print(f"[1/6] Ham veri okunuyor: {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    initial_rows, initial_cols = df.shape
    stats = [{"step": "0_raw_loaded", "rows": initial_rows, "cols": initial_cols, "removed_rows": 0, "note": "Ham veri yüklendi"}]

    # 1. NaN ve Inf temizliği
    print("[2/6] NaN ve Inf değerleri kontrol ediliyor...")
    before = len(df)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    removed = before - len(df)
    stats.append({"step": "1_drop_nan_inf", "rows": len(df), "cols": df.shape[1], "removed_rows": removed, "note": "NaN ve Inf satırları silindi"})

    # 2. Tam kopya (Duplicate) satır temizliği
    print("[3/6] Tam kopya (duplicate) satırlar kontrol ediliyor...")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    stats.append({"step": "2_drop_duplicates", "rows": len(df), "cols": df.shape[1], "removed_rows": removed, "note": "Birebir kopya satırlar silindi"})

    # 3. Çelişkili satır temizliği (Özellikleri aynı, etiketi farklı)
    print("[4/6] Çelişkili satırlar kontrol ediliyor...")
    before = len(df)
    feature_cols = [c for c in df.columns if c != "label"]
    conflict_mask = df.duplicated(subset=feature_cols, keep=False)
    df = df[~conflict_mask].reset_index(drop=True)
    removed = before - len(df)
    stats.append({"step": "3_drop_conflicts", "rows": len(df), "cols": df.shape[1], "removed_rows": removed, "note": "Özellikleri aynı etiketi farklı satırlar silindi"})

    # 4. Sabit (varyansı 0) sütunların temizliği
    print("[5/6] Sabit (varyansı 0) sütunlar temizleniyor...")
    const_cols = [c for c in feature_cols if df[c].nunique() <= 1]
    if const_cols:
        df = df.drop(columns=const_cols)
    stats.append({
        "step": "4_drop_constant_cols",
        "rows": len(df),
        "cols": df.shape[1],
        "removed_rows": 0,
        "note": f"Silinen {len(const_cols)} sabit sütun: {', '.join(const_cols)}",
    })

    # 5. Etiketleri 0-6 sayısal değerlere dönüştürme
    print("[6/6] Etiketler 0-6 sayısal kodlara dönüştürülüyor...")
    unknown_labels = set(df["label"].unique()) - set(LABEL_MAP.keys())
    if unknown_labels:
        raise ValueError(f"Tanımlanmamış etiket bulundu: {unknown_labels}")
    df["label"] = df["label"].map(LABEL_MAP).astype("int8")

    # Çıktı klasörlerinin varlığından emin ol ve kaydet
    os.makedirs(os.path.dirname(OUTPUT_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_STATS_PATH), exist_ok=True)

    df.to_parquet(OUTPUT_DATA_PATH, index=False)
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(OUTPUT_STATS_PATH, index=False)

    print("\n--- TEMİZLİK TAMAMLANDI ---")
    print(f"Final boyut      : {df.shape[0]} satır, {df.shape[1]} sütun ({df.shape[1] - 1} özellik + 1 etiket)")
    print(f"Silinen sütunlar : {const_cols}")
    print(f"Temiz veri yolu  : {OUTPUT_DATA_PATH}")
    print(f"Rapor yolu       : {OUTPUT_STATS_PATH}")
    print("\nSınıf dağılımı (0-6):")
    print(df["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()