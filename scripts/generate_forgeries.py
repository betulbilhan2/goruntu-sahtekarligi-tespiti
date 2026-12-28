"""Taşıyıcı görüntülerden sahte örnekler ve doğru maskeler üretir.

Örnek (geliştirme kümesi, CoMoFoD orijinallerinden):
    python scripts/generate_forgeries.py \
        --hosts-list splits/comofod_dev_originals.txt \
        --out data/generated/dev --seed 42
"""

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forgery import GenerationConfig, generate_dataset  # noqa: E402


def collect(pattern=None, list_file=None):
    paths = []
    if pattern:
        paths += sorted(glob.glob(pattern))
    if list_file:
        if not Path(list_file).exists():
            sys.exit(f"HATA: {list_file} bulunamadı. Bu dosyayı prepare_comofod.py üretir; "
                     "önce CoMoFoD hücresini çalıştırın.")
        paths += [line.strip() for line in Path(list_file).read_text().splitlines()
                  if line.strip()]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"HATA: {len(missing)} görüntü bulunamadı (ilki: {missing[0]}). "
                 "CoMoFoD klasörü taşınmış veya eksik açılmış olabilir.")
    return [Path(p) for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hosts", help="taşıyıcı görüntüler için glob deseni")
    parser.add_argument("--hosts-list", help="her satırda bir yol olan dosya")
    parser.add_argument("--donors", help="bağışçılar için glob (varsayılan: taşıyıcılar)")
    parser.add_argument("--out", required=True, help="çıktı klasörü")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--q3", type=int, nargs="+", default=[90],
                        help="son kayıt kalite(leri), ör. --q3 70 80 90 100")
    args = parser.parse_args()

    hosts = collect(args.hosts, args.hosts_list)
    donors = collect(args.donors) if args.donors else None
    if not hosts:
        parser.error("Hiç taşıyıcı görüntü bulunamadı (--hosts veya --hosts-list).")

    config = GenerationConfig(q3_values=tuple(args.q3))
    rows = generate_dataset(hosts, args.out, donor_paths=donors,
                            config=config, seed=args.seed)

    counts = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"{len(rows)} örnek üretildi -> {args.out}")
    for kind, n in sorted(counts.items()):
        print(f"  {kind:<10} {n}")


if __name__ == "__main__":
    main()
