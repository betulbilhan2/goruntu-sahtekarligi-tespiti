"""Test değerlendirmesi için ortak yardımcılar (Faz 5).

İki test kaynağı vardır; ikisi de sistemin ayar sırasında HİÇ görmediği veridir:
 1. CoMoFoD test kimlikleri (180): her kimliğin gerçek sahtesi (NNN_F.png,
    doğru maske NNN_B.png) ve orijinali (NNN_O.png). CoMoFoD'un kendi
    readme.txt dosyasından her kimliğin dönüşüm grubu (öteleme, döndürme,
    ölçekleme, bozma, birleşik) ve kopyalanan bölgenin alanı okunur.
 2. Kontrollü test kümesi: aynı 180 orijinalden, geliştirme kümesiyle AYNI
    tarifle üretilen sahteler (scripts/generate_forgeries.py). Dönüşüm türü
    (0°, 10°, 30°, ölçek 0.9, 1.1) bilindiği için dayanıklılık ölçülür.

Ayarlar configs/ altındaki sabit dosyalardan gelir; burada hiçbir parametre
değiştirilmez.
"""

import csv
import glob
import os
import re
from pathlib import Path

import cv2
import numpy as np

from .copy_move import detect_copy_move
from .io_utils import read_image
from .metrics import pixel_scores
from .stats import wilson_interval

# CoMoFoD readme.txt'deki gruplar (kimlik aralıkları readme'deki başlıklara göre)
COMOFOD_GROUPS = [(1, 40, "öteleme"), (41, 80, "döndürme"), (81, 120, "ölçekleme"),
                  (121, 159, "bozma"), (160, 200, "birleşik")]
AREA_BINS = [(0, 1500, "küçük (<1500 px)"), (1500, 5000, "orta (1500–5000 px)"),
             (5000, 10 ** 9, "büyük (>5000 px)")]


def comofod_group(image_id):
    i = int(image_id)
    for lo, hi, name in COMOFOD_GROUPS:
        if lo <= i <= hi:
            return name
    return "bilinmiyor"


def area_bin(area):
    if area is None or not np.isfinite(area):
        return "bilinmiyor"
    for lo, hi, name in AREA_BINS:
        if lo <= area < hi:
            return name
    return "bilinmiyor"


def parse_comofod_readme(path):
    """readme.txt -> {kimlik: kopyalanan (ilk) bölgenin dönüşüm öncesi alanı (piksel)}."""
    areas = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\s*(\d{3})\s+(\d+)", line)
        if m:
            areas[m.group(1)] = float(m.group(2))
    return areas


def find_comofod_readme(comofod_dir):
    found = glob.glob(os.path.join(comofod_dir, "**", "readme.txt"), recursive=True)
    return found[0] if found else None


def load_comofod_test(comofod_dir, ids_file):
    """CoMoFoD test kimliklerinin sahte (F) ve orijinal (O) örnekleri."""
    ids = Path(ids_file).read_text().split()
    readme = find_comofod_readme(comofod_dir)
    areas = parse_comofod_readme(readme) if readme else {}
    index = {Path(p).name: p for p in glob.glob(os.path.join(comofod_dir, "**", "*.png"),
                                                 recursive=True)}
    samples, missing = [], []
    for i in ids:
        f, b, o = (index.get(f"{i}_{s}.png") for s in ("F", "B", "O"))
        if not (f and b and o):
            missing.append(i)
            continue
        common = dict(dataset="comofod", group=comofod_group(i), area=areas.get(i, np.nan))
        samples.append(dict(sample_id=f"{i}_F", kind="forged", path=f, mask_paths=[b],
                            mask_threshold=127, **common))
        samples.append(dict(sample_id=f"{i}_O", kind="authentic", path=o, mask_paths=[],
                            mask_threshold=127, **common))
    if missing:
        raise FileNotFoundError(f"{len(missing)} test kimliğinin F/B/O dosyası eksik "
                                f"(ilk: {missing[0]})")
    return samples, readme


def variant_label(row):
    """Kontrollü örneğin dönüşüm etiketi (tablolarda satır adı)."""
    kind = row["kind"]
    if kind != "copy_move":
        return {"authentic": "orijinal", "removal": "silme", "splicing": "dışarıdan ekleme"}.get(kind, kind)
    angle, scale = float(row["angle"]), float(row["scale"])
    if scale != 1.0:
        return f"kopya ölçek {scale:g}"
    return f"kopya {angle:g}°"


def load_controlled(data_dir):
    """generate_forgeries.py çıktısı (manifest.csv) -> örnek listesi."""
    manifest = Path(data_dir) / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} yok; önce kontrollü test kümesini üretin.")
    samples = []
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
        masks = [] if r["kind"] == "authentic" else \
            [str(Path(data_dir) / r["mask_path"])] + \
            ([str(Path(data_dir) / r["mask_source_path"])] if r["kind"] != "splicing" else [])
        samples.append(dict(dataset="controlled", sample_id=r["sample_id"], kind=r["kind"],
                            group=variant_label(r), area=np.nan,
                            path=str(Path(data_dir) / r["image_path"]),
                            mask_paths=masks, mask_threshold=0))
    return samples


def ground_truth(sample, shape):
    """Doğru maske: kopyala-yapıştırda kaynak ∪ hedef (yöntem simetrik).

    Splicing'te kaynak aynı görüntüde değildir; SIFT için doğru cevap "kopya yok"
    olduğundan splicing örnekleri kopyala-yapıştır açısından ORİJİNAL gibi
    puanlanır (işaretlenen her piksel yanlış alarmdır).
    """
    gt = np.zeros(shape, bool)
    if sample["kind"] == "splicing":
        return gt
    for p in sample["mask_paths"]:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Maske okunamadı: {p}")
        gt |= m > sample["mask_threshold"]
    return gt


PER_SAMPLE_FIELDS = ["dataset", "sample_id", "kind", "group", "area", "pred_forged",
                     "n_transforms", "n_keypoints", "f1", "iou", "precision", "recall",
                     "seconds"]


def evaluate(samples, params, out_csv, progress_every=100, log=print):
    """Örnekleri sabit ayarla değerlendirir; sonuçları satır satır CSV'ye yazar.

    Kaldığı yerden devam eder: CSV'de zaten olan örnekler atlanır (Colab
    bağlantısı koparsa hücreyi yeniden çalıştırmak yeterlidir).
    """
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        with open(out_csv, encoding="utf-8") as f:
            done = {(r["dataset"], r["sample_id"]) for r in csv.DictReader(f)}
    todo = [s for s in samples if (s["dataset"], s["sample_id"]) not in done]
    log(f"{params.detector.upper()}: {len(samples)} örnek, {len(done)} tanesi önceden "
        f"tamamlanmış, {len(todo)} kaldı")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_csv.exists() or out_csv.stat().st_size == 0
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PER_SAMPLE_FIELDS)
        if new_file:
            writer.writeheader()
        total_sec = 0.0
        for n, s in enumerate(todo, 1):
            img = read_image(s["path"])
            out = detect_copy_move(img, params)
            sc = pixel_scores(out["mask"], ground_truth(s, img.shape[:2]))
            total_sec += out["seconds"]
            writer.writerow(dict(
                dataset=s["dataset"], sample_id=s["sample_id"], kind=s["kind"],
                group=s["group"], area=s["area"], pred_forged=int(out["is_forged"]),
                n_transforms=len(out["transforms"]), n_keypoints=out["n_keypoints"],
                f1=round(sc["f1"], 4), iou=round(sc["iou"], 4),
                precision=sc["precision"], recall=sc["recall"],
                seconds=round(out["seconds"], 3)))
            if n % progress_every == 0 or n == len(todo):
                f.flush()
                log(f"  {n}/{len(todo)}  (ortalama {total_sec / n:.2f} sn/görüntü)")


# --------------------------------------------------------------------------
# Özet tablolar
# --------------------------------------------------------------------------

def rate_row(label, flags, f1=None, iou=None, rate_name="tespit"):
    """Bir grup için oran + %95 Wilson aralığı (+ isteğe bağlı piksel F1/IoU)."""
    flags = np.asarray(flags, dtype=bool)
    k, n = int(flags.sum()), int(flags.size)
    lo, hi = wilson_interval(k, n)
    row = dict(grup=label, olcut=rate_name, adet=n, k=k,
               oran=k / n if n else np.nan, alt=lo, ust=hi)
    if f1 is not None:
        row.update(piksel_f1=float(np.mean(f1)) if len(f1) else np.nan,
                   iou=float(np.mean(iou)) if len(iou) else np.nan)
    return row


def summarize(df):
    """Örnek bazındaki sonuçlardan rapor tablosu üretir (pandas DataFrame alır/verir).

    - Sahteler için 'tespit' oranı (+ piksel F1, IoU)
    - Orijinaller ve splicing için 'yanlış alarm' oranı
    """
    import pandas as pd

    rows = []
    df = df.copy()
    df["pred_forged"] = df["pred_forged"].astype(int).astype(bool)

    def add(dataset, label, sub):
        if sub.empty:
            return
        kind = sub["kind"].iloc[0]
        if kind in ("authentic", "splicing"):
            r = rate_row(label, sub["pred_forged"], rate_name="yanlış alarm")
        else:
            r = rate_row(label, sub["pred_forged"], sub["f1"], sub["iou"])
        rows.append(dict(veri=dataset, **r))

    com = df[df.dataset == "comofod"]
    if not com.empty:
        add("comofod", "TÜM sahteler", com[com.kind == "forged"])
        for name in [g[2] for g in COMOFOD_GROUPS]:
            add("comofod", f"sahte: {name}", com[(com.kind == "forged") & (com.group == name)])
        forged = com[com.kind == "forged"].copy()
        forged["bin"] = forged["area"].astype(float).map(area_bin)
        for name in [b[2] for b in AREA_BINS]:
            add("comofod", f"sahte, bölge {name}", forged[forged["bin"] == name])
        add("comofod", "orijinaller", com[com.kind == "authentic"])

    ctl = df[df.dataset == "controlled"]
    if not ctl.empty:
        order = ["kopya 0°", "kopya 10°", "kopya 30°", "kopya ölçek 0.9", "kopya ölçek 1.1",
                 "silme", "orijinal", "dışarıdan ekleme"]
        add("kontrollü", "TÜM kopya + silme", ctl[ctl.kind.isin(["copy_move", "removal"])])
        for name in order:
            add("kontrollü", name, ctl[ctl.group == name])
    return pd.DataFrame(rows)


def image_level_counts(df):
    """CoMoFoD (180 sahte + 180 orijinal, dengeli) için görüntü düzeyi ölçütler."""
    com = df[df.dataset == "comofod"]
    pred = com["pred_forged"].astype(int).astype(bool).to_numpy()
    true = (com["kind"] == "forged").to_numpy()
    tp, fp = int((pred & true).sum()), int((pred & ~true).sum())
    fn, tn = int((~pred & true).sum()), int((~pred & ~true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1,
                accuracy=(tp + tn) / max(len(pred), 1))
