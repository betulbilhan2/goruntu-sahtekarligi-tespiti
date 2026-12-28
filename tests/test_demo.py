"""Demo modülünün testleri (Gradio gerektirmez; arayüz testi Gradio kuruluysa çalışır).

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

from src.copy_move import CopyMoveParams  # noqa: E402
from src.demo import (DETAIL_HEADERS, analyze_upload, describe_transform,  # noqa: E402
                      details_rows, resize_max_side, verdict_markdown)

SIFT = CopyMoveParams(sift_contrast=0.01, ratio=0.5, min_inliers=8)
ORB = CopyMoveParams(detector="orb", ratio=0.8, min_inliers=5)


@pytest.fixture
def astronaut():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def _copy_patch(img, src=(300, 180), dst=(60, 330), size=110):
    """Dokulu bir parçayı (astronotun göğsü) başka bir yere kopyalar."""
    out = img.copy()
    (sx, sy), (dx, dy) = src, dst
    out[dy:dy + size, dx:dx + size] = img[sy:sy + size, sx:sx + size]
    return out


def test_detects_copy_in_jpeg_file(tmp_path, astronaut):
    path = tmp_path / "sahte.jpg"
    cv2.imwrite(str(path), _copy_patch(astronaut), [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = analyze_upload(path, SIFT, ORB)
    assert res.sift["is_forged"]
    assert res.info["format"] == "JPEG" and abs(res.info["jpeg_quality"] - 90) <= 2
    assert res.ela_quality == res.info["jpeg_quality"]
    t = res.transforms[0]
    assert abs(t["shift_px"] - np.hypot(240, 150)) < 5 and t["angle_deg"] < 2
    md = verdict_markdown(res)
    assert "BULUNDU" in md and "JPEG" in md
    rows = details_rows(res)
    assert len(rows) == 2 and all(len(r) == len(DETAIL_HEADERS) for r in rows)


def test_authentic_png_warns_about_ela(tmp_path, astronaut):
    path = tmp_path / "orijinal.png"
    cv2.imwrite(str(path), astronaut)
    res = analyze_upload(path, SIFT)
    assert not res.sift["is_forged"] and res.orb is None
    md = verdict_markdown(res)
    assert "bulunamadı" in md and "JPEG değil" in md and "kanıtlamaz" in md


def test_large_image_is_downscaled_but_shift_reported_in_original_pixels(tmp_path, astronaut):
    big = cv2.resize(_copy_patch(astronaut), (1536, 1536), interpolation=cv2.INTER_CUBIC)
    path = tmp_path / "buyuk.jpg"
    cv2.imwrite(str(path), big, [cv2.IMWRITE_JPEG_QUALITY, 92])
    res = analyze_upload(path, SIFT, max_side=512)
    assert res.analysis_size == (512, 512) and res.factor == pytest.approx(1 / 3)
    assert res.sift_rgb.shape == res.ela_rgb.shape == res.original_rgb.shape == (512, 512, 3)
    assert res.sift["is_forged"]
    assert abs(res.transforms[0]["shift_px"] - 3 * np.hypot(240, 150)) < 15
    assert "küçültüldü" in verdict_markdown(res)


def test_resize_keeps_small_images():
    img = np.zeros((300, 200, 3), np.uint8)
    out, f = resize_max_side(img, 768)
    assert out is img and f == 1.0
    out, f = resize_max_side(np.zeros((1000, 2000, 3), np.uint8), 500)
    assert out.shape == (250, 500, 3) and f == 0.25


def test_describe_transform_uses_point_moves_not_matrix_offset():
    a = np.radians(30)
    M = np.hstack([0.9 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]),
                   [[500.0], [-300.0]]])                  # öteleme terimi büyük ama anlamsız
    points = np.array([[10, 10], [20, 10], [40, 10], [70, 70], [80, 70], [100, 70]], np.float32)
    t = dict(matrix=M, n_inliers=3, scale=0.9, src_idx=np.array([0, 1, 2]), dst_idx=np.array([3, 4, 5]))
    d = describe_transform(t, points, factor=0.5)
    assert d == dict(n_inliers=3, angle_deg=30.0, scale=1.11, shift_px=round(np.hypot(60, 60) / 0.5))


def test_unreadable_file_raises(tmp_path):
    bad = tmp_path / "bozuk.jpg"
    bad.write_bytes(b"bu bir resim degil")
    with pytest.raises(FileNotFoundError):
        analyze_upload(bad, SIFT)


def test_build_app_if_gradio_installed():
    pytest.importorskip("gradio")
    from src.demo import build_app
    assert build_app(SIFT, ORB) is not None
