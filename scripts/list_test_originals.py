"""CoMoFoD test kimliklerinin orijinal görüntü listesini yazar.

Kontrollü test kümesi (scripts/generate_forgeries.py) bu listeyi taşıyıcı
olarak kullanır. Geliştirme kimlikleriyle çakışma olursa durur.

Kullanım:
 python scripts/list_test_originals.py --comofod-dir data/comofod --splits-dir splits
"""

import argparse
import glob
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comofod-dir", default="data/comofod")
    parser.add_argument("--splits-dir", default="splits")
    args = parser.parse_args()

    splits = Path(args.splits_dir)
    test_ids = (splits / "comofod_test_ids.txt").read_text().split()
    dev_ids = set((splits / "comofod_dev_ids.txt").read_text().split())
    overlap = dev_ids & set(test_ids)
    if overlap:
        sys.exit(f"HATA: geliştirme ve test kimlikleri çakışıyor: {sorted(overlap)[:5]}")

    index = {Path(p).name: p for p in glob.glob(os.path.join(args.comofod_dir, "**", "*_O.png"),
                                                 recursive=True)}
    paths, missing = [], []
    for i in test_ids:
        p = index.get(f"{i}_O.png")
        (paths if p else missing).append(p or i)
    if missing:
        sys.exit(f"HATA: {len(missing)} test kimliğinin orijinali yok (ilk: {missing[0]})")

    out = splits / "comofod_test_originals.txt"
    out.write_text("\n".join(sorted(paths)) + "\n")
    print(f"{len(paths)} test orijinali yazıldı -> {out} "
          f"(geliştirme kimlikleriyle çakışma yok)")


if __name__ == "__main__":
    main()
