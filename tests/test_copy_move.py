"""Kopyala-yapıştır modülünün testleri.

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

from src.copy_move import (CopyMoveParams, detect_copy_move, draw_result,  # noqa: E402
                           estimate_transforms, g2nn_pairs)
from src.forgery import copy_move  # noqa: E402
from src.io_utils import jpeg_roundtrip  # noqa: E402
from src.metrics import pixel_scores  # noqa: E402


@pytest.fixture
def astronaut():
    return jpeg_roundtrip(cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR), 90)


def _forge(img, angle=0.0, scale=1.0, seed=0, frac=0.2):
    r = copy_move(img, np.random.default_rng(seed), region_frac=frac, angle=angle, scale=scale)
    return jpeg_roundtrip(r.image, 90), (r.mask > 0) | (r.mask_source > 0), r.params


@pytest.mark.parametrize("detector", ["sift", "orb"])
def test_detects_plain_copy_move(astronaut, detector):
    forged, gt, info = _forge(astronaut, seed=3)
    params = CopyMoveParams(detector=detector, sift_contrast=0.02,
                            ratio=0.6 if detector == "sift" else 0.7, min_inliers=5)
    out = detect_copy_move(forged, params)
    assert out["is_forged"]
    t = out["transforms"][0]
    shift = np.array([info["dst_x"] - info["src_x"], info["dst_y"] - info["src_y"]], float)
    found = t["matrix"][:, 2]
    assert np.allclose(np.abs(found), np.abs(shift), atol=4)   # yön (kaynak/hedef) belirsiz olabilir
    # ORB'nin noktaları daha dağınık olduğu için maskesi SIFT'inkinden kabadır.
    assert pixel_scores(out["mask"], gt)["f1"] > (0.4 if detector == "sift" else 0.3)


def test_detects_rotated_copy(astronaut):
    # Tohum 0 kaynağı dokulu bir bölgeye düşürür. Düz bölgelerde SIFT nokta
    # bulamaz; bu bilinen bir sınırlılıktır ve bu testin konusu değildir.
    forged, gt, _ = _forge(astronaut, angle=30.0, seed=0, frac=0.22)
    out = detect_copy_move(forged, CopyMoveParams(sift_contrast=0.02, ratio=0.6, min_inliers=5))
    assert out["is_forged"]
    assert pixel_scores(out["mask"], gt)["f1"] > 0.3


def test_no_false_alarm_on_authentic(astronaut):
    out = detect_copy_move(astronaut, CopyMoveParams(sift_contrast=0.02, ratio=0.6, min_inliers=5))
    assert not out["is_forged"] and not out["mask"].any()


def test_g2nn_ratio_and_distance_filter():
    points = np.array([[0, 0], [100, 0], [5, 0], [200, 200]], np.float32)
    # Nokta 0'ın en yakın komşusu 1 (mesafe 1), sonra 3 (mesafe 10): oran 0.1 -> kabul
    # Nokta 2'nin en yakın komşusu 0 ama yalnızca 5 px uzakta -> uzaklık filtresi eler
    idx = np.array([[1, 3], [0, 3], [0, 1], [1, 0]])
    dist = np.array([[1.0, 10.0], [1.0, 10.0], [1.0, 10.0], [5.0, 6.0]])
    pairs = g2nn_pairs(points, idx, dist, ratio=0.5, min_distance=20)
    assert pairs.tolist() == [[0, 1]]


def test_ransac_handles_mixed_pair_directions():
    """Çiftlerin yarısı ters yönde verilse de tek bir dönüşüm ve tüm çiftler bulunmalı."""
    rng = np.random.default_rng(0)
    src = rng.uniform(50, 150, (20, 2)).astype(np.float32)
    dst = src + np.array([200, 120], np.float32)
    points = np.concatenate([src, dst])
    pairs = np.array([[i, i + 20] if i % 2 else [i + 20, i] for i in range(20)])
    ts = estimate_transforms(points, pairs, CopyMoveParams(min_inliers=8))
    assert len(ts) == 1 and ts[0]["n_inliers"] == 20
    assert np.allclose(np.abs(ts[0]["matrix"][:, 2]), [200, 120], atol=1)


def test_draw_result_shape(astronaut):
    forged, _, _ = _forge(astronaut, seed=3)
    out = detect_copy_move(forged, CopyMoveParams(sift_contrast=0.02, ratio=0.6, min_inliers=5))
    vis = draw_result(forged, out)
    assert vis.shape == forged.shape and vis.dtype == np.uint8
