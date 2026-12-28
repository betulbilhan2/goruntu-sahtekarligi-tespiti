"""Güven aralığı ve test değerlendirme yardımcılarının testleri.

Çalıştırma: python -m pytest -q
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from skimage import data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.copy_move import CopyMoveParams  # noqa: E402
from src.evaluation import (area_bin, comofod_group, evaluate, ground_truth,  # noqa: E402
                            image_level_counts, load_comofod_test, load_controlled,
                            parse_comofod_readme, summarize, variant_label)
from src.stats import format_rate, wilson_interval  # noqa: E402


# ---------------------------------------------------------------- Wilson
def test_wilson_known_values():
    lo, hi = wilson_interval(2, 20)              # teknik notlardaki örnek
    assert lo == pytest.approx(0.0279, abs=1e-3) and hi == pytest.approx(0.3010, abs=1e-3)
    lo, hi = wilson_interval(18, 180)
    assert lo == pytest.approx(0.0642, abs=1e-3) and hi == pytest.approx(0.1528, abs=1e-3)


def test_wilson_edges():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17        # 0/20 bile "kesin 0" demek değildir
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.83 < lo < 0.85
    assert all(np.isnan(wilson_interval(0, 0)))
    with pytest.raises(ValueError):
        wilson_interval(5, 3)


def test_format_rate():
    assert format_rate(2, 20) == "%10 [%3–30] (2/20)"


# ---------------------------------------------------------------- CoMoFoD bilgisi
def test_groups_and_bins():
    assert comofod_group("001") == "öteleme" and comofod_group("080") == "döndürme"
    assert comofod_group("120") == "ölçekleme" and comofod_group("159") == "bozma"
    assert comofod_group("160") == "birleşik" and comofod_group("200") == "birleşik"
    assert area_bin(360) == "küçük (<1500 px)" and area_bin(3927) == "orta (1500–5000 px)"
    assert area_bin(37208) == "büyük (>5000 px)" and area_bin(float("nan")) == "bilinmiyor"


def test_parse_readme(tmp_path):
    p = tmp_path / "readme.txt"
    p.write_text("TRANSLATION\n\n001 2122\n004 998 (2)\nROTATION\n043 3540[3647] R10\n")
    assert parse_comofod_readme(p) == {"001": 2122.0, "004": 998.0, "043": 3540.0}


def test_variant_label():
    assert variant_label(dict(kind="copy_move", angle="30.0", scale="1.0")) == "kopya 30°"
    assert variant_label(dict(kind="copy_move", angle="0.0", scale="0.9")) == "kopya ölçek 0.9"
    assert variant_label(dict(kind="removal", angle="0.0", scale="1.0")) == "silme"
    assert variant_label(dict(kind="authentic", angle="", scale="")) == "orijinal"


# ---------------------------------------------------------------- uçtan uca (mini veri)
@pytest.fixture
def mini(tmp_path):
    """2 CoMoFoD kimliği (F/B/O + readme) ve 3 örnekli kontrollü küme."""
    a = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    forged = a.copy()
    forged[330:440, 60:170] = a[180:290, 300:410]
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[330:440, 60:170] = 255
    mask[180:290, 300:410] = 255
    com = tmp_path / "comofod" / "CoMoFoD_small_v2"
    com.mkdir(parents=True)
    for i in ("005", "045"):
        cv2.imwrite(str(com / f"{i}_F.png"), forged)
        cv2.imwrite(str(com / f"{i}_B.png"), mask)
        cv2.imwrite(str(com / f"{i}_O.png"), a)
    (com / "readme.txt").write_text("005 9852\n045 403[419] R2\n")
    ids = tmp_path / "ids.txt"
    ids.write_text("005\n045\n")

    ctl = tmp_path / "test"
    (ctl / "images").mkdir(parents=True)
    (ctl / "masks").mkdir()
    dst = np.zeros(a.shape[:2], np.uint8); dst[330:440, 60:170] = 255
    src = np.zeros(a.shape[:2], np.uint8); src[180:290, 300:410] = 255
    rows = []
    for idx, (kind, img) in enumerate([("authentic", a), ("copy_move", forged), ("splicing", forged)]):
        sid = f"h_{idx:02d}_{kind}_q90"
        cv2.imwrite(str(ctl / f"images/{sid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(ctl / f"masks/{sid}_mask.png"), dst if kind != "authentic" else 0 * dst)
        cv2.imwrite(str(ctl / f"masks/{sid}_src.png"), src if kind == "copy_move" else 0 * src)
        rows.append(dict(sample_id=sid, kind=kind, angle="0.0" if kind != "authentic" else "",
                         scale="1.0" if kind != "authentic" else "",
                         image_path=f"images/{sid}.jpg", mask_path=f"masks/{sid}_mask.png",
                         mask_source_path=f"masks/{sid}_src.png"))
    with open(ctl / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return tmp_path, ids, ctl


def test_end_to_end_and_resume(mini):
    tmp, ids, ctl = mini
    samples, readme = load_comofod_test(str(tmp / "comofod"), ids)
    assert readme and len(samples) == 4
    assert {s["group"] for s in samples} == {"öteleme", "döndürme"}
    samples += load_controlled(ctl)
    splice = [s for s in samples if s["kind"] == "splicing"][0]
    assert not ground_truth(splice, (512, 512)).any()     # splicing: SIFT için doğru cevap "kopya yok"

    out = tmp / "res.csv"
    params = CopyMoveParams(sift_contrast=0.01, ratio=0.5, min_inliers=8)
    logs = []
    evaluate(samples, params, out, log=logs.append)
    df = pd.read_csv(out)
    assert len(df) == 7
    evaluate(samples, params, out, log=logs.append)       # ikinci çalıştırma hiçbir şey eklemez
    assert len(pd.read_csv(out)) == 7 and "0 kaldı" in logs[-1]

    com = df[df.dataset == "comofod"]
    assert com[com.kind == "forged"].pred_forged.all() and not com[com.kind == "authentic"].pred_forged.any()

    table = summarize(df)
    row = table[(table.veri == "comofod") & (table.grup == "TÜM sahteler")].iloc[0]
    assert row.adet == 2 and row.k == 2 and row.olcut == "tespit" and row.piksel_f1 > 0.4
    fa = table[(table.veri == "comofod") & (table.grup == "orijinaller")].iloc[0]
    assert fa.olcut == "yanlış alarm" and fa.k == 0 and fa.ust > 0
    assert set(table[table.veri == "kontrollü"].grup) >= {"kopya 0°", "orijinal", "dışarıdan ekleme"}
    il = image_level_counts(df)
    assert il["tp"] == 2 and il["tn"] == 2 and il["accuracy"] == 1.0
