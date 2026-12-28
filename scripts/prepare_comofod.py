"""CoMoFoD arşivini açar, yapısını raporlar ve geliştirme/test ayrımını yapar.

CoMoFoD resmi sitesinden (https://www.vcl.fer.hr/comofod/) elle indirilip
Google Drive'a konmalıdır. Bu script:
  1. Arşivi (zip veya rar) data/comofod/ altına açar,
  2. Dosya adlarındaki "001_..." biçimindeki görüntü kimliklerini bulur,
  3. Hangi dosya türlerinin bulunduğunu özetler (dosya adlandırmasını
     varsaymak yerine çalıştırma anında kontrol etmek için),
  4. Kimlikleri sabit tohumla ~20 geliştirme + geri kalanı test olarak ayırır
     ve splits/ klasörüne yazar.

Geliştirme kümesi yalnızca parametre ayarı içindir; test kimlikleri ayar
sırasında asla kullanılmaz.
"""

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ID_PATTERN = re.compile(r"^(\d{3})_(.+)$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract(archive, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif archive.suffix.lower() == ".rar":
        tool = shutil.which("unrar") or shutil.which("unar")
        if tool is None:
            sys.exit("rar açmak için: !apt-get install -y unrar")
        cmd = [tool, "x", "-o+", str(archive), str(dest)] if "unrar" in tool else \
              [tool, "-o", str(dest), str(archive)]
        subprocess.run(cmd, check=True)
    else:
        sys.exit(f"Desteklenmeyen arşiv türü: {archive.suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", help="CoMoFoD arşivinin yolu (zip/rar)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--splits-dir", default="splits")
    parser.add_argument("--n-dev", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-ids", type=int, default=200,
                        help="beklenen görüntü kimliği sayısı (CoMoFoD small: 200)")
    args = parser.parse_args()

    root = Path(args.data_dir) / "comofod"
    if args.archive:
        print(f"Açılıyor: {args.archive} -> {root}")
        extract(Path(args.archive), root)

    files = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    if not files:
        sys.exit(f"{root} altında görüntü bulunamadı.")

    by_id = {}
    suffixes = Counter()
    for p in files:
        m = ID_PATTERN.match(p.stem)
        if m:
            by_id.setdefault(m.group(1), []).append(p)
            suffixes[m.group(2) + p.suffix.lower()] += 1

    print(f"Toplam görüntü dosyası: {len(files)}, farklı görüntü kimliği: {len(by_id)}")
    if args.expected_ids and len(by_id) != args.expected_ids:
        print(f"UYARI: {args.expected_ids} kimlik bekleniyordu, {len(by_id)} bulundu. "
              "Arşiv eksik açılmış veya açılma hâlâ sürüyor olabilir. "
              "Devam etmeden önce kontrol edin.")
    print("En sık dosya türleri (kimlikten sonraki ek):")
    for suffix, n in suffixes.most_common(15):
        print(f"  ..._{suffix:<20} {n}")

    ids = sorted(by_id)
    rng = np.random.default_rng(args.seed)
    dev_ids = sorted(rng.choice(ids, size=min(args.n_dev, len(ids)), replace=False))
    test_ids = [i for i in ids if i not in set(dev_ids)]

    splits = Path(args.splits_dir)
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "comofod_dev_ids.txt").write_text("\n".join(dev_ids) + "\n")
    (splits / "comofod_test_ids.txt").write_text("\n".join(test_ids) + "\n")

    # Geliştirme kimliklerinin orijinal (manipüle edilmemiş) görüntüleri,
    # ELA ayarı için sentetik splicing örneklerinde taşıyıcı olarak kullanılır.
    originals = sorted(p for i in dev_ids for p in by_id[i]
                       if ID_PATTERN.match(p.stem).group(2) == "O")
    (splits / "comofod_dev_originals.txt").write_text(
        "\n".join(str(p) for p in originals) + ("\n" if originals else ""))

    print(f"Geliştirme: {len(dev_ids)} kimlik, test: {len(test_ids)} kimlik")
    print(f"Geliştirme orijinali bulundu: {len(originals)} "
          "(0 ise dosya adlandırması farklıdır; yukarıdaki listeye bakın)")


if __name__ == "__main__":
    main()
