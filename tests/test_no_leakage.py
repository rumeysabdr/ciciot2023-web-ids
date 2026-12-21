"""
test_no_leakage.py
03_split_verify.py ciktilari icin otomatik sizinti ve bolme testleri.

Kullanim (repo ana klasorunden, 03_split_verify.py calistiktan sonra):
  pytest tests -v
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

KLASOR = os.path.join("data", "processed")
SPLIT_YOLU = os.path.join(KLASOR, "splits_10seeds.json")
SENARYOLAR = ("balanced", "realistic")
ETIKET = "label"

if not os.path.exists(SPLIT_YOLU):
    pytest.skip("Once scripts/03_split_verify.py calistirilmali.", allow_module_level=True)

with open(SPLIT_YOLU, "r", encoding="utf-8") as f:
    SPLITS = json.load(f)


@pytest.fixture(scope="module", params=SENARYOLAR)
def senaryo(request):
    df = pd.read_parquet(os.path.join(KLASOR, f"{request.param}_clean.parquet"))
    X = df.drop(columns=[ETIKET])
    ozet = pd.util.hash_pandas_object(X + 0.0, index=False).to_numpy()
    return request.param, df, ozet


def test_on_tohum_var(senaryo):
    ad, _, _ = senaryo
    assert len(SPLITS[ad]) == 10


def test_etiketler_0_6(senaryo):
    _, df, _ = senaryo
    assert set(df[ETIKET].unique()) == set(range(7))


def test_senaryo_icinde_tekrar_yok(senaryo):
    _, _, ozet = senaryo
    assert len(np.unique(ozet)) == len(ozet)


def test_kumeler_ayrik_ve_tam(senaryo):
    ad, df, _ = senaryo
    for seed, b in SPLITS[ad].items():
        tr, va, te = set(b["train"]), set(b["val"]), set(b["test"])
        assert not (tr & va) and not (tr & te) and not (va & te), f"{ad}/{seed}: indeks kesisimi"
        assert len(tr) + len(va) + len(te) == len(df), f"{ad}/{seed}: tekrarlanan indeks"
        assert tr | va | te == set(range(len(df))), f"{ad}/{seed}: eksik satir"


def test_ozet_kesisimi_sifir(senaryo):
    ad, _, ozet = senaryo
    for seed, b in SPLITS[ad].items():
        h = {k: set(ozet[np.asarray(b[k])]) for k in ("train", "val", "test")}
        assert not (h["train"] & h["val"]), f"{ad}/{seed}: egitim-dogrulama sizintisi"
        assert not (h["train"] & h["test"]), f"{ad}/{seed}: egitim-test sizintisi"
        assert not (h["val"] & h["test"]), f"{ad}/{seed}: dogrulama-test sizintisi"


def test_katmanli_oranlar(senaryo):
    """Her sinifin her kumedeki payi %70/%15/%15'ten en fazla 2 satir sapabilir."""
    ad, df, _ = senaryo
    y = df[ETIKET].to_numpy()
    toplam = pd.Series(y).value_counts()
    for seed, b in SPLITS[ad].items():
        for kume, oran in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
            sayi = pd.Series(y[np.asarray(b[kume])]).value_counts()
            for sinif, n in toplam.items():
                assert abs(sayi.get(sinif, 0) - n * oran) <= 2, f"{ad}/{seed}/{kume}/sinif {sinif}"


def test_bolmeler_tohuma_gore_farkli(senaryo):
    ad, _, _ = senaryo
    testler = {tuple(b["test"][:50]) for b in SPLITS[ad].values()}
    assert len(testler) == 10
