"""Sahte üretim modülünün doğruluk testleri.

Çalıştırma: python -m pytest -q
"""

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forgery import (GenerationConfig, copy_move, generate_dataset,  # noqa: E402
                         removal, splicing)
from src.io_utils import jpeg_roundtrip, posix_cksum, read_image  # noqa: E402


@pytest.fixture
def host():
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)  # 512x512 renkli


@pytest.fixture
def donor():
    return cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)     # 400x600 renkli


def _boxes(params):
    s = params["region_side"]
    return (params["src_x"], params["src_y"], s), (params["dst_x"], params["dst_y"], s)


def test_copy_move_changes_only_masked_pixels(host):
    rng = np.random.default_rng(0)
    r = copy_move(host, rng, region_frac=0.15)
    m = r.mask > 0
    # Maske dışındaki pikseller birebir aynı kalmalı.
    assert np.array_equal(r.image[~m], host[~m])
    # Maske içi, kaynak bölgenin birebir kopyası olmalı.
    (sx, sy, s), (dx, dy, _) = _boxes(r.params)
    assert np.array_equal(r.image[dy:dy + s, dx:dx + s], host[sy:sy + s, sx:sx + s])
    assert m.sum() == s * s
    # Kaynak ve hedef maskeleri çakışmamalı.
    assert not np.any(m & (r.mask_source > 0))


def test_copy_move_rotation_and_scale(host):
    for angle, scale in [(30.0, 1.0), (0.0, 0.9), (0.0, 1.1)]:
        rng = np.random.default_rng(1)
        r = copy_move(host, rng, angle=angle, scale=scale)
        m = r.mask > 0
        assert m.any()
        assert np.array_equal(r.image[~m], host[~m])
        side = r.params["region_side"]
        # Ölçekli kopyanın alanı yaklaşık scale^2 kadar değişmeli.
        assert abs(m.sum() / (side * side) - scale ** 2) < 0.15


def test_removal_uses_adjacent_source(host):
    rng = np.random.default_rng(2)
    r = removal(host, rng)
    m = r.mask > 0
    assert np.array_equal(r.image[~m], host[~m])
    (sx, sy, s), (dx, dy, _) = _boxes(r.params)
    assert np.array_equal(r.image[dy:dy + s, dx:dx + s], host[sy:sy + s, sx:sx + s])
    dist = max(abs(sx - dx), abs(sy - dy))
    assert s <= dist <= 1.5 * s + 1          # komşu ama çakışmayan


def test_splicing_pastes_donor_content(host, donor):
    rng = np.random.default_rng(3)
    r = splicing(host, donor, rng)
    m = r.mask > 0
    (sx, sy, s), (dx, dy, _) = _boxes(r.params)
    assert np.array_equal(r.image[dy:dy + s, dx:dx + s], donor[sy:sy + s, sx:sx + s])
    assert np.array_equal(r.image[~m], host[~m])
    assert not r.mask_source.any()


def test_jpeg_roundtrip_is_lossy_and_validates(host):
    out = jpeg_roundtrip(host, 70)
    assert out.shape == host.shape and out.dtype == np.uint8
    assert not np.array_equal(out, host)
    with pytest.raises(ValueError):
        jpeg_roundtrip(host, 0)


def _write_hosts(tmp_path):
    paths = []
    for name, arr in [("astronaut", data.astronaut()), ("coffee", data.coffee()),
                      ("chelsea", data.chelsea())]:
        p = tmp_path / "hosts" / f"{name}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        paths.append(p)
    return paths


def test_generate_dataset_is_reproducible(tmp_path):
    hosts = _write_hosts(tmp_path)
    cfg = GenerationConfig(q3_values=(80, 95))
    rows_a = generate_dataset(hosts, tmp_path / "a", config=cfg, seed=7)
    rows_b = generate_dataset(hosts, tmp_path / "b", config=cfg, seed=7)
    assert rows_a == rows_b
    for row in rows_a:
        a = (tmp_path / "a" / row["image_path"]).read_bytes()
        b = (tmp_path / "b" / row["image_path"]).read_bytes()
        assert a == b
    # Taşıyıcı başına: 1 orijinal + 5 copy-move + 2 silme + 2 splicing = 10, x2 kalite
    assert len(rows_a) == 3 * 10 * 2
    assert (tmp_path / "a" / "manifest.csv").exists()


def test_saved_files_match_manifest(tmp_path):
    hosts = _write_hosts(tmp_path)
    rows = generate_dataset(hosts, tmp_path / "out", seed=1)
    for row in rows:
        img = read_image(tmp_path / "out" / row["image_path"])
        mask = cv2.imread(str(tmp_path / "out" / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        assert img.shape[:2] == mask.shape
        assert set(np.unique(mask)) <= {0, 255}
        if row["kind"] == "authentic":
            assert mask.max() == 0
        else:
            assert mask.max() == 255
            # Manipülasyon küçük bir bölgeyi etkiler; görüntü genelinde benzerlik yüksek kalır.
            assert row["ssim_vs_authentic"] > 0.85
        if row["kind"] == "splicing":
            assert row["donor"] and row["donor"] != row["host"]
            assert row["q2"] != ""


@pytest.mark.skipif(shutil.which("cksum") is None, reason="cksum yok")
def test_posix_cksum_matches_unix(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(np.random.default_rng(0).integers(0, 256, 100_000, dtype=np.uint8).tobytes())
    expected = int(subprocess.run(["cksum", str(p)], capture_output=True,
                                  text=True).stdout.split()[0])
    assert posix_cksum(p) == expected
