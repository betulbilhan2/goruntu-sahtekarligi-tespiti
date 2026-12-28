"""ELA ısı haritalarını eşik kullanmadan değerlendirir (piksel AUC).

ELA bu projede ikili maske üretmez; ısı haritası olarak şüpheli alanları
gösterir. Bir ısı haritasının ne kadar işe yaradığını eşik seçmeden ölçmek için
piksel AUC kullanılır: 0.5 = harita sahte bölge hakkında bilgi taşımıyor,
1.0 = sahte bölge her zaman en parlak yer.

Ayrıca her örnek için "isabet" raporlanır: sahte bölgenin ortalama ELA değeri,
görüntünün geri kalanındaki en yüksek %1'lik dilimi (99. yüzdelik) aşıyor mu?
Bu, bir analistin ısı haritasına bakınca bölgeyi fark etme ihtimalinin kaba
bir göstergesidir.

Kullanım:
    python scripts/evaluate_ela.py --data data/generated/dev --out results/ela_dev.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ela import ELAParams, ela_map, estimate_jpeg_quality  # noqa: E402
from src.io_utils import read_image  # noqa: E402
from src.metrics import pixel_auc  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/generated/dev",
                        help="manifest.csv içeren klasör")
    parser.add_argument("--out", default="results/ela_dev.csv")
    args = parser.parse_args()

    manifest = Path(args.data) / "manifest.csv"
    if not manifest.exists():
        sys.exit(f"HATA: {manifest} bulunamadı. Önce sahte üretim adımını çalıştırın.")
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    params = ELAParams()

    t0 = time.time()
    out_rows = []
    for r in rows:
        if r["kind"] == "authentic":
            continue                       # sahte bölge yok, AUC tanımsız
        img_path = Path(args.data) / r["image_path"]
        gt = cv2.imread(str(Path(args.data) / r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        q = estimate_jpeg_quality(img_path) or params.fallback_quality
        score = ela_map(read_image(img_path), q, params.smooth_sigma)
        outside = score[~gt]
        out_rows.append(dict(
            sample_id=r["sample_id"], kind=r["kind"], quality=q,
            auc=round(pixel_auc(score, gt), 4),
            inside_outside_ratio=round(float(score[gt].mean() / max(outside.mean(), 1e-6)), 3),
            hit=bool(score[gt].mean() > np.percentile(outside, 99)),
        ))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"{len(out_rows)} sahte örnek değerlendirildi ({time.time() - t0:.0f} sn)\n")
    print(f"  {'tür':<10} {'adet':>4} {'ort. AUC':>9} {'medyan AUC':>11} "
          f"{'iç/dış oranı':>13} {'isabet':>7}")
    for kind in sorted({r["kind"] for r in out_rows}):
        rs = [r for r in out_rows if r["kind"] == kind]
        aucs = [r["auc"] for r in rs]
        print(f"  {kind:<10} {len(rs):>4} {np.mean(aucs):>9.3f} {np.median(aucs):>11.3f} "
              f"{np.median([r['inside_outside_ratio'] for r in rs]):>13.2f} "
              f"{np.mean([r['hit'] for r in rs]):>7.2f}")
    print("\nAUC 0.5 = bilgi yok, 1.0 = kusursuz. 'isabet' = sahte bölgenin ortalaması "
          "görüntünün geri kalanının 99. yüzdeliğini aşıyor.")
    print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
