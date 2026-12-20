"""
metrics.py
Tum modeller (RF, LightGBM, XGBoost) icin ortak metrik hesaplama ve
results/ klasorune standart CSV kaydetme modulu.

Sabit sutun semasi:
model, senaryo, seed, sinif, recall, precision, f1, pr_auc, fpr
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Ekip sozlesmesindeki kilitli etiket haritasi
LABEL_MAP = {
    0: "BenignTraffic",
    1: "Uploading_Attack",
    2: "Backdoor_Malware",
    3: "XSS",
    4: "SqlInjection",
    5: "CommandInjection",
    6: "BrowserHijacking",
}

SINIF_IDLERI = list(LABEL_MAP.keys())


def evaluate_and_save(
    y_true,
    y_pred,
    y_proba,
    model: str,
    senaryo: str,
    seed: int,
    output_dir: str = "results",
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Her sinif (0-6) icin recall, precision, f1, pr_auc ve fpr hesaplar.
    Sonuclari results/<model>_metrics.csv dosyasina ekler (append) ve DataFrame dondurur.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=SINIF_IDLERI, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=SINIF_IDLERI)
    toplam = cm.sum()

    satirlar = []
    for idx, sinif_id in enumerate(SINIF_IDLERI):
        # One-vs-Rest FPR = FP / (FP + TN)
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = toplam - (tp + fp + fn)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        # One-vs-Rest PR-AUC (Average Precision)
        y_true_bin = (y_true == sinif_id).astype(int)
        if y_true_bin.sum() > 0:
            pr_auc = average_precision_score(y_true_bin, y_proba[:, idx])
        else:
            pr_auc = 0.0

        satirlar.append(
            {
                "model": model,
                "senaryo": senaryo,
                "seed": seed,
                "sinif": LABEL_MAP[sinif_id],
                "recall": round(float(recall[idx]), 6),
                "precision": round(float(precision[idx]), 6),
                "f1": round(float(f1[idx]), 6),
                "pr_auc": round(float(pr_auc), 6),
                "fpr": round(float(fpr), 6),
            }
        )

    sonuc_df = pd.DataFrame(satirlar)

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        csv_yolu = os.path.join(output_dir, f"{model}_metrics.csv")
        dosya_var = os.path.exists(csv_yolu)
        sonuc_df.to_csv(csv_yolu, mode="a", header=not dosya_var, index=False)

    return sonuc_df


if __name__ == "__main__":
    # Gercek veriyi beklemeden modulun dogru calistigini test eden sahte veri
    rng = np.random.default_rng(42)
    n_samples = 700
    y_true_test = rng.integers(0, 7, size=n_samples)
    y_proba_test = rng.dirichlet(np.ones(7), size=n_samples)
    y_pred_test = np.argmax(y_proba_test, axis=1)

    df_test = evaluate_and_save(
        y_true_test,
        y_pred_test,
        y_proba_test,
        model="TEST_RF",
        senaryo="balanced",
        seed=42,
        save_csv=False,  # Testte results/ klasorunu kirletme
    )
    print("=== METRICS.PY TEST CIKTISI ===")
    print(df_test.to_string(index=False))