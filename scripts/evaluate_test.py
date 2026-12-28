"""Kopyala-yapıştır tespitini TEST verisinde, sabit ayarlarla değerlendirir (Faz 5).

Ayarlar configs/copy_move_{sift,orb}.json dosyalarından okunur ve DEĞİŞTİRİLMEZ.
Test verisi:
 - CoMoFoD test kimlikleri: gerçek sahteler (NNN_F.png) + orijinaller (NNN_O.png)
 - Kontrollü test kümesi (--controlled): aynı orijinallerden üretilmiş sahteler

Uzun sürer (SIFT ~1 sn/görüntü). Sonuçlar örnek örnek yazıldığı için bağlantı
koparsa aynı komutu yeniden çalıştırmak yeterlidir; biten örnekler atlanır.

Çıktılar:
 results/test_{sift,orb}_per_sample.csv   örnek bazında sonuçlar
 results/test_summary.csv                  oranlar + %95 güven aralıkları

Kullanım:
 python scripts/evaluate_test.py --detectors sift orb \\
     --comofod-dir data/comofod --ids splits/comofod_test_ids.txt \\
     --controlled data/generated/test
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.copy_move import CopyMoveParams  # noqa: E402
from src.evaluation import (evaluate, image_level_counts, load_comofod_test,  # noqa: E402
                            load_controlled, summarize)
from src.stats import format_rate  # noqa: E402


def print_summary(det, table):
    print(f"\n{'=' * 78}\n{det.upper()} — test sonuçları (oran [%95 güven aralığı] (k/n))\n{'=' * 78}")
    for veri, sub in table.groupby("veri", sort=False):
        print(f"\n[{veri}]")
        for r in sub.itertuples():
            extra = (f"  piksel F1 {r.piksel_f1:.3f}  IoU {r.iou:.3f}"
                     if r.olcut == "tespit" and pd.notna(r.piksel_f1) else "")
            print(f"  {r.grup:<30} {r.olcut:<13} {format_rate(r.k, r.adet):<26}{extra}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detectors", nargs="+", default=["sift", "orb"], choices=["sift", "orb"])
    parser.add_argument("--comofod-dir", default="data/comofod")
    parser.add_argument("--ids", default="splits/comofod_test_ids.txt")
    parser.add_argument("--controlled", default="data/generated/test",
                        help="kontrollü test kümesi (manifest.csv); 'none' ile atlanır")
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    if "dev" in Path(args.ids).name or "/dev" in args.controlled:
        sys.exit("DURDURULDU: bu script yalnızca TEST verisi içindir.")

    samples, readme = load_comofod_test(args.comofod_dir, args.ids)
    print(f"CoMoFoD test: {len(samples) // 2} kimlik (sahte + orijinal = {len(samples)} örnek); "
          f"readme: {readme or 'bulunamadı (bölge alanı raporlanmayacak)'}")
    if args.controlled.lower() != "none":
        ctl = load_controlled(args.controlled)
        print(f"Kontrollü test kümesi: {len(ctl)} örnek ({args.controlled})")
        samples += ctl

    results = Path(args.results_dir)
    for det in args.detectors:
        params = CopyMoveParams.from_json(Path(args.configs_dir) / f"copy_move_{det}.json")
        print(f"\n{det.upper()} ayarları (sabit): {params.to_dict()}")
        evaluate(samples, params, results / f"test_{det}_per_sample.csv")

    # Özet: o ana kadar tamamlanmış tüm yöntemlerden (ör. önce SIFT, sonra ORB çalıştırıldıysa)
    summaries = []
    for det in ["sift", "orb"]:
        out_csv = results / f"test_{det}_per_sample.csv"
        if not out_csv.exists():
            continue
        df = pd.read_csv(out_csv)
        table = summarize(df)
        table.insert(0, "yontem", det.upper())
        summaries.append(table)
        print_summary(det, table)
        if (df.dataset == "comofod").any():
            il = image_level_counts(df)
            n_f, n_o = (df[df.dataset == "comofod"].kind == "forged").sum(), \
                (df[df.dataset == "comofod"].kind == "authentic").sum()
            print(f"\n  CoMoFoD görüntü düzeyi ({n_f} sahte + {n_o} orijinal): "
                  f"doğruluk {il['accuracy']:.3f}, kesinlik {il['precision']:.3f}, "
                  f"duyarlılık {il['recall']:.3f}, F1 {il['f1']:.3f} "
                  f"(TP {il['tp']}, FP {il['fp']}, FN {il['fn']}, TN {il['tn']})")
        print(f"  Ortalama süre: {df['seconds'].mean():.2f} sn/görüntü")

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(results / "test_summary.csv", index=False)
    print(f"\nKaydedildi: {results}/test_summary.csv ve test_*_per_sample.csv")


if __name__ == "__main__":
    main()
