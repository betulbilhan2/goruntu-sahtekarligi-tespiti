"""Kopyala-yapıştır (SIFT / ORB) parametrelerini GELİŞTİRME kümesinde seçer.

Kullanılan veri
    1. Sentetik geliştirme kümesi (data/generated/dev): orijinal, copy_move, removal
       örnekleri. Doğru maske = kaynak + hedef bölge (yöntem ikisini birden işaretler).
       Splicing örnekleri hedef puana katılmaz (kopya içermezler); bilgi amaçlı
       olarak "yanlış alarm" oranları ayrıca raporlanır.
    2. (İsteğe bağlı) CoMoFoD geliştirme görüntülerinin GERÇEK sahte halleri
       (--comofod-dir klasöründe NNN_F.png ve maskesi NNN_B.png).

Puan
    Tüm örneklerin ortalama piksel F1'i (orijinalde boş maske = 1, bkz. src/metrics.py).

Izgara
    SIFT: kontrast eşiği x g2NN oranı x en az uyumlu eşleşme sayısı
    ORB : g2NN oranı x en az uyumlu eşleşme sayısı
    SIFT ve ORB için en iyi ayarlar ayrı dosyalara yazılır ve bundan sonra DEĞİŞMEZ:
    configs/copy_move_sift.json, configs/copy_move_orb.json

Kullanım:
    python scripts/tune_copy_move.py --dev data/generated/dev [--comofod-dir comofod_dev]
"""

import argparse
import csv
import glob
import itertools
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.copy_move import (CopyMoveParams, build_masks, estimate_transforms,  # noqa: E402
                           extract_features, g2nn_pairs, knn_self)
from src.io_utils import read_image  # noqa: E402
from src.metrics import pixel_scores  # noqa: E402

SIFT_CONTRASTS = [0.01, 0.02, 0.04]
SIFT_RATIOS = [0.5, 0.6, 0.7]
ORB_RATIOS = [0.6, 0.7, 0.8]
MIN_INLIERS = [4, 5, 6, 8]
TARGET_KINDS = ("authentic", "copy_move", "removal", "comofod")


def load_samples(dev_dir, comofod_dir, comofod_ids=None):
    samples = []
    manifest = Path(dev_dir) / "manifest.csv"
    if not manifest.exists():
        sys.exit(f"HATA: {manifest} bulunamadı. Önce 01 notebook'undaki sahte üretim "
                 "hücresini çalıştırın.")
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
        gt = cv2.imread(str(Path(dev_dir) / r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        src = cv2.imread(str(Path(dev_dir) / r["mask_source_path"]), cv2.IMREAD_GRAYSCALE) > 0
        samples.append(dict(sample_id=r["sample_id"], kind=r["kind"],
                            path=str(Path(dev_dir) / r["image_path"]), gt=gt | src))
    if comofod_dir:
        forged = sorted(glob.glob(os.path.join(comofod_dir, "**", "*_F.png"), recursive=True))
        if comofod_ids:
            # Yalnızca geliştirme kimlikleri: test görüntüleri ayara karışmasın.
            allowed = set(Path(comofod_ids).read_text().split())
            forged = [f for f in forged if Path(f).name.split("_")[0] in allowed]
            if len(forged) != len(allowed):
                sys.exit(f"HATA: {len(allowed)} geliştirme kimliğinden {len(forged)} tanesinin "
                         f"_F.png dosyası bulundu.")
        if not forged:
            sys.exit(f"HATA: {comofod_dir} içinde *_F.png bulunamadı.")
        for f in forged:
            b = f.replace("_F.png", "_B.png")
            gt = cv2.imread(b, cv2.IMREAD_GRAYSCALE)
            if gt is None:
                sys.exit(f"HATA: maske yok: {b}")
            samples.append(dict(sample_id=Path(f).stem, kind="comofod", path=f, gt=gt > 127))
    return samples


def run(samples, cache, params):
    """Önceden hesaplanmış özellik ve komşularla tek bir ayarı değerlendirir."""
    out = []
    for s, c in zip(samples, cache):
        pairs = c["pairs"][params.ratio]
        transforms = estimate_transforms(c["points"], pairs, params)
        mask_src, mask_dst = build_masks(s["gt"].shape, c["points"], transforms,
                                         params.mask_dilate)
        out.append(dict(kind=s["kind"], pred_forged=bool(transforms),
                        **pixel_scores(mask_src | mask_dst, s["gt"])))
    return out


def summarize(results):
    target = [r for r in results if r["kind"] in TARGET_KINDS]
    forged = [r for r in target if r["kind"] != "authentic"]
    authentic = [r for r in target if r["kind"] == "authentic"]
    splicing = [r for r in results if r["kind"] == "splicing"]
    return dict(
        objective=float(np.mean([r["f1"] for r in target])),
        detection_rate=float(np.mean([r["pred_forged"] for r in forged])),
        forged_pixel_f1=float(np.mean([r["f1"] for r in forged])),
        authentic_false_alarm=float(np.mean([r["pred_forged"] for r in authentic]))
        if authentic else float("nan"),
        splicing_false_alarm=float(np.mean([r["pred_forged"] for r in splicing]))
        if splicing else float("nan"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", default="data/generated/dev")
    parser.add_argument("--comofod-dir", default=None,
                        help="CoMoFoD görüntülerinin (NNN_F.png, NNN_B.png) bulunduğu klasör")
    parser.add_argument("--comofod-ids", default=None,
                        help="kullanılacak kimlikler (ör. splits/comofod_dev_ids.txt); "
                             "klasörde test görüntüleri de varsa ZORUNLU")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--configs-dir", default="configs")
    args = parser.parse_args()

    samples = load_samples(args.dev, args.comofod_dir, args.comofod_ids)
    images = [read_image(s["path"]) for s in samples]
    counts = {k: sum(s["kind"] == k for s in samples) for k in sorted({s["kind"] for s in samples})}
    print(f"{len(samples)} örnek yüklendi: {counts}")

    grid_rows, best = [], {}
    feature_sets = [("sift", c) for c in SIFT_CONTRASTS] + [("orb", None)]
    for detector, contrast in feature_sets:
        base = CopyMoveParams(detector=detector, sift_contrast=contrast or 0.04)
        ratios = SIFT_RATIOS if detector == "sift" else ORB_RATIOS
        t0 = time.perf_counter()
        cache = []
        for img in images:                       # pahalı adımlar her görüntü için bir kez
            points, desc, norm = extract_features(img, base)
            if desc is None:
                cache.append(dict(points=points, pairs={r: np.zeros((0, 2), np.int64)
                                                        for r in ratios}))
                continue
            idx, dist = knn_self(desc, norm, base.k)
            cache.append(dict(points=points, pairs={r: g2nn_pairs(points, idx, dist, r,
                                                                  base.min_distance)
                                                    for r in ratios}))
        sec_per_image = (time.perf_counter() - t0) / len(images)
        label = f"{detector}" + (f" (kontrast {contrast})" if contrast else "")
        print(f"  {label}: özellikler hazır, görüntü başına {sec_per_image:.2f} sn")
        for ratio, min_inl in itertools.product(ratios, MIN_INLIERS):
            params = CopyMoveParams(detector=detector, sift_contrast=contrast or 0.04,
                                    ratio=ratio, min_inliers=min_inl)
            summary = summarize(run(samples, cache, params))
            grid_rows.append(dict(detector=detector, sift_contrast=contrast or "",
                                  ratio=ratio, min_inliers=min_inl,
                                  sec_per_image=round(sec_per_image, 3), **summary))
            if detector not in best or summary["objective"] > best[detector][1]["objective"]:
                best[detector] = (params, summary, cache, sec_per_image)

    results_dir, configs_dir = Path(args.results_dir), Path(args.configs_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "copy_move_tuning_grid.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
        writer.writeheader()
        writer.writerows(grid_rows)

    n_auth = sum(s["kind"] == "authentic" for s in samples)
    n_target = sum(s["kind"] in TARGET_KINDS for s in samples)
    print(f"\nHiçbir şey işaretlemeyen sistemin puanı (taban çizgisi): {n_auth / n_target:.3f}")
    kinds = list(counts)
    for detector, (params, summary, cache, sec) in best.items():
        (configs_dir / f"copy_move_{detector}.json").write_text(json.dumps(dict(
            params=params.to_dict(), selected_on="development set", dev_dir=str(args.dev),
            comofod_dir=args.comofod_dir, n_samples=len(samples), dev_summary=summary,
            sec_per_image=sec), indent=2, ensure_ascii=False))
        final = run(samples, cache, params)
        with open(results_dir / f"copy_move_{detector}_dev_per_sample.csv", "w",
                  newline="", encoding="utf-8") as f:
            fields = ["sample_id", "kind", "pred_forged", "f1", "iou", "precision", "recall"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for s, r in zip(samples, final):
                writer.writerow({"sample_id": s["sample_id"], **{k: r[k] for k in fields[1:]}})
        extra = f", kontrast={params.sift_contrast}" if detector == "sift" else ""
        print(f"\n{detector.upper()} SEÇİLEN AYAR: oran={params.ratio}, "
              f"en az uyumlu={params.min_inliers}{extra}  ({sec:.2f} sn/görüntü)")
        print(f"  hedef puan {summary['objective']:.3f} | tespit oranı {summary['detection_rate']:.2f}"
              f" | sahtelerde piksel F1 {summary['forged_pixel_f1']:.3f}"
              f" | orijinalde yanlış alarm {summary['authentic_false_alarm']:.2f}"
              f" | splicing'te yanlış alarm {summary['splicing_false_alarm']:.2f}")
        print(f"  {'tür':<10} {'adet':>4} {'tespit':>7} {'piksel F1':>10} {'IoU':>6}")
        for kind in kinds:
            rs = [r for r in final if r["kind"] == kind]
            print(f"  {kind:<10} {len(rs):>4} {np.mean([r['pred_forged'] for r in rs]):>7.2f} "
                  f"{np.mean([r['f1'] for r in rs]):>10.3f} {np.mean([r['iou'] for r in rs]):>6.3f}")
    print(f"\nKaydedildi: {configs_dir}/copy_move_sift.json, {configs_dir}/copy_move_orb.json, "
          f"{results_dir}/copy_move_tuning_grid.csv")


if __name__ == "__main__":
    main()
