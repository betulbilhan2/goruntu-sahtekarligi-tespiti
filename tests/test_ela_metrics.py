"""ELA ve ölçüm modüllerinin testleri.

Çalıştırma: python -m pytest -q
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ela import analyze, analyze_file, ela_map, estimate_jpeg_quality  # noqa: E402
from src.io_utils import jpeg_roundtrip  # noqa: E402
from src.metrics import image_level, pixel_auc, pixel_scores  # noqa: E402


@pytest.fixture
def astronaut():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


# ------------------------------- metrics ----------------------------------

def test_pixel_scores_known_values():
    gt = np.zeros((10, 10), np.uint8); gt[:, :5] = 255          # 50 piksel
    pred = np.zeros((10, 10), np.uint8); pred[:, 3:8] = 255     # 50 piksel, 20 ortak
    s = pixel_scores(pred, gt)
    assert (s["tp"], s["fp"], s["fn"]) == (20, 30, 30)
    assert s["precision"] == pytest.approx(0.4)
    assert s["recall"] == pytest.approx(0.4)
    assert s["f1"] == pytest.approx(0.4)
    assert s["iou"] == pytest.approx(20 / 80)
    assert pixel_scores(gt, gt)["f1"] == 1.0


def test_pixel_scores_authentic_rule():
    empty = np.zeros((8, 8), np.uint8)
    some = empty.copy(); some[0, 0] = 255
    assert pixel_scores(empty, empty)["f1"] == 1.0      # doğru: hiçbir şey işaretlenmedi
    assert pixel_scores(some, empty)["f1"] == 0.0       # yanlış alarm


def test_image_level_counts():
    r = image_level([True, True, False, False], [True, False, True, False])
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)
    assert r["accuracy"] == 0.5 and r["f1"] == pytest.approx(0.5)


def test_pixel_auc_extremes_and_ties():
    gt = np.zeros((10, 10)); gt[:3] = 1
    assert pixel_auc(gt * 5, gt) == 1.0                 # kusursuz harita
    assert pixel_auc(-gt, gt) == 0.0                    # ters harita
    assert pixel_auc(np.zeros((10, 10)), gt) == 0.5     # bilgisiz (hepsi eşit) harita
    assert np.isnan(pixel_auc(gt, np.zeros((10, 10))))  # sahte bölge yok


# ------------------------------- ELA --------------------------------------

def test_quality_estimation_is_exact(astronaut, tmp_path):
    for q in range(10, 101, 10):
        p = tmp_path / f"{q}.jpg"
        cv2.imwrite(str(p), astronaut, [cv2.IMWRITE_JPEG_QUALITY, q])
        assert estimate_jpeg_quality(p) == q
    png = tmp_path / "x.png"
    cv2.imwrite(str(png), astronaut)
    assert estimate_jpeg_quality(png) is None


def test_analyze_outputs(astronaut):
    img = jpeg_roundtrip(astronaut, 90)
    out = analyze(img, quality=90)
    assert out["error_map"].shape == out["score_map"].shape == img.shape[:2]
    assert out["heatmap"].shape == img.shape and out["heatmap"].dtype == np.uint8
    assert out["quality_used"] == 90


def test_analyze_file_uses_estimated_quality(astronaut, tmp_path):
    p = tmp_path / "x.jpg"
    cv2.imwrite(str(p), astronaut, [cv2.IMWRITE_JPEG_QUALITY, 75])
    assert analyze_file(p)["quality_used"] == 75


def test_ela_highlights_region_with_different_history(astronaut):
    """Sıkıştırılmamış bir parça, defalarca sıkıştırılmış bir görüntüye eklenirse
    ELA o bölgede daha yüksek olmalı (ders kitabı ELA senaryosu)."""
    host = jpeg_roundtrip(jpeg_roundtrip(astronaut, 90), 90)
    patch = cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)[100:180, 200:280]
    forged = host.copy()
    forged[300:380, 60:140] = patch
    forged = jpeg_roundtrip(forged, 90)
    score = ela_map(forged, 90)
    inside = np.zeros(score.shape, bool); inside[308:372, 68:132] = True   # kenar hariç iç bölge
    assert score[inside].mean() > 1.2 * score[~inside].mean()
    gt = np.zeros(score.shape, bool); gt[300:380, 60:140] = True
    assert pixel_auc(score, gt) > 0.6
