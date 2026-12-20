"""
xgb_ortak.py
XGBoost betiklerinin (04_train_xgb.py, 05_learning_curve_xgb.py) ortak
ayarlari ve yardimci fonksiyonlari. Yalnizca XGBoost betikleri kullanir;
diger modellerin dosyalarini etkilemez.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, recall_score
from xgboost import XGBClassifier

from metrics import LABEL_MAP, SINIF_IDLERI

ETIKET = "label"
BENIGN_ID = 0
WEB_IDLERI = [i for i in SINIF_IDLERI if i != BENIGN_ID]
SENARYOLAR = ("balanced", "realistic")
SENARYO_ADLARI = {"balanced": "Dengeli Normal", "realistic": "Gerçekçi Normal-Baskın"}

# D0 icin sabit, hiperparametre aramasi YAPILMAMIS varsayilan ayarlar.
# (XGBoost'un kendi varsayilanlari acikca yazilmistir; Subat'taki esit butceli
#  hiperparametre aramasinda degisecektir.)
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "tree_method": "hist",
    "eval_metric": "mlogloss",
    "n_jobs": -1,
}

DEGERLENDIRME_KUMESI = "val"  # test kumesi kilitli; Faz 1-3 boyunca kullanilmaz


def model_olustur(seed: int) -> XGBClassifier:
    return XGBClassifier(**XGB_PARAMS, random_state=seed)


def veri_yukle(senaryo: str):
    veri_yolu = os.path.join("data", "processed", f"{senaryo}_clean.parquet")
    split_yolu = os.path.join("data", "processed", "splits_10seeds.json")
    df = pd.read_parquet(veri_yolu)
    with open(split_yolu, "r", encoding="utf-8") as f:
        splits = json.load(f)[senaryo]
    X = df.drop(columns=[ETIKET])
    y = df[ETIKET].to_numpy().astype(int)
    return X, y, splits


def genel_metrikler(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    benign = y_true == BENIGN_ID
    return {
        # Operasyonel yanlis alarm orani: Normal trafigin saldiri sanilma orani
        "yanlis_alarm_orani": float((y_pred[benign] != BENIGN_ID).mean()) if benign.any() else 0.0,
        "makro_f1": f1_score(y_true, y_pred, labels=SINIF_IDLERI, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "web_ort_recall": float(np.mean(
            recall_score(y_true, y_pred, labels=WEB_IDLERI, average=None, zero_division=0)
        )),
    }


def karisiklik(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=SINIF_IDLERI)


def eski_satirlari_sil(csv_yolu: str, senaryo: str, sutun: str = "senaryo"):
    """Ayni senaryo yeniden calistirildiginda kendi CSV dosyamizdaki eski
    satirlari siler (metrics.py ekleme modunda yazdigi icin)."""
    if os.path.exists(csv_yolu):
        eski = pd.read_csv(csv_yolu)
        eski = eski[eski[sutun] != senaryo]
        if len(eski):
            eski.to_csv(csv_yolu, index=False)
        else:
            os.remove(csv_yolu)


def md_tablo(df: pd.DataFrame) -> str:
    basliklar = [str(c) for c in df.columns]
    satirlar = ["| " + " | ".join(basliklar) + " |", "|" + "|".join([" --- "] * len(basliklar)) + "|"]
    for _, r in df.iterrows():
        satirlar.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(satirlar)


def bin_ayrac(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def ort_ss(seri: pd.Series, basamak: int = 3) -> str:
    return f"{seri.mean():.{basamak}f} ± {seri.std(ddof=1):.{basamak}f}"
