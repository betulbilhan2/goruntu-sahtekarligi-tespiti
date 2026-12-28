"""Kontrollü sahte görüntü üretimi (doğru maskeleriyle birlikte).

Neden gerekli?
    CoMoFoD orijinalleri (_O.png) temiz görüntülerdir.
    Sistemi puanlayabilmek için hangi piksellerin değiştirildiğini
    bildiğimiz sahte görüntülere ihtiyacımız var. Bu modül üç tür
    manipülasyon üretir ve her biri için doğru maskeyi (ground truth) kaydeder:

    1. copy_move : Görüntünün bir parçası kopyalanıp aynı görüntüde uzak bir
                   yere yapıştırılır (isteğe bağlı döndürme / ölçekleme ile).
    2. removal   : Bir bölge, hemen yanındaki bir parçayla örtülür
                   ("klon damgası" ile nesne silme). Teknik olarak bir copy-move'dur.
    3. splicing  : Başka bir görüntüden (bağışçı) alınan parça yapıştırılır.

Sıkıştırma geçmişi:
    ELA'nın çalışabilmesi için gerçek hayattaki gibi bir JPEG geçmişi gerekir:
        - Taşıyıcı (host) görüntü önce Q1 ile kaydedilir (kameranın kaydı).
        - Splicing'te bağışçı parça Q2 ile sıkıştırılmıştır (başka kaynak).
        - Manipülasyondan sonra son hali Q3 ile kaydedilir (sahtecinin kaydı).
    Orijinal (authentic) örnekler de aynı Q1 -> Q3 zincirinden geçirilir;
    böylece orijinal ile sahte arasındaki tek fark manipülasyonun kendisi olur.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .io_utils import jpeg_roundtrip, read_image, save_jpeg, save_png, to_mask


@dataclass
class ForgeryResult:
    """Tek bir manipülasyonun sonucu (son JPEG kaydından ÖNCEKİ hali)."""

    image: np.ndarray            # manipüle edilmiş görüntü (BGR, uint8)
    mask: np.ndarray             # yapıştırılan (hedef) bölge, 0/255
    mask_source: np.ndarray      # kopyalanan kaynak bölge, 0/255 (splicing'te boş)
    params: dict                 # konum, açı, ölçek gibi bilgiler (manifest'e yazılır)


# --------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# --------------------------------------------------------------------------

def _region_side(img_shape, region_frac):
    """Kare bölgenin kenar uzunluğunu görüntü boyutuna göre hesaplar."""
    side = int(round(min(img_shape[:2]) * region_frac))
    return max(side, 16)  # çok küçük bölgelerde anahtar nokta bulunamaz


def _warp_patch(patch, angle, scale):
    """Parçayı merkezine göre döndürür/ölçekler.

    Döndürülen kare, köşeleri taşacağı için daha büyük bir tuvale sığdırılır.
    Parçayla birlikte bir "geçerlilik maskesi" de döndürülür; yapıştırırken
    yalnızca bu maskenin 1 olduğu pikseller kullanılır (köşelerdeki boşluklar değil).
    """
    h, w = patch.shape[:2]
    if angle == 0 and scale == 1.0:
        return patch.copy(), np.ones((h, w), dtype=bool)

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    # Dönüşüm sonrası köşelerin nereye gittiğine bakıp yeni tuval boyutunu bul.
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
    moved = corners @ M.T
    new_w = int(np.ceil(moved[:, 0].max() - moved[:, 0].min()))
    new_h = int(np.ceil(moved[:, 1].max() - moved[:, 1].min()))
    # Parçayı yeni tuvalin ortasına taşı.
    M[0, 2] -= moved[:, 0].min()
    M[1, 2] -= moved[:, 1].min()

    warped = cv2.warpAffine(patch, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones((h, w), dtype=np.float32)
    valid = cv2.warpAffine(ones, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.99
    return warped, valid


def _paste(host, patch, valid, x, y):
    """Parçayı (x, y) sol üst köşesine yapıştırır; yeni görüntü ve maske döner."""
    out = host.copy()
    ph, pw = patch.shape[:2]
    target = out[y:y + ph, x:x + pw]
    target[valid] = patch[valid]
    mask = np.zeros(host.shape[:2], dtype=bool)
    mask[y:y + ph, x:x + pw] = valid
    return out, mask


def _random_xy(rng, img_shape, patch_shape):
    """Parçanın görüntü içine tamamen sığacağı rastgele bir sol üst köşe seçer."""
    H, W = img_shape[:2]
    ph, pw = patch_shape[:2]
    if ph > H or pw > W:
        raise ValueError("Parça görüntüden büyük; region_frac değerini küçültün.")
    return int(rng.integers(0, W - pw + 1)), int(rng.integers(0, H - ph + 1))


def _boxes_overlap(a, b, gap=0):
    """İki dikdörtgen (x, y, w, h) çakışıyor mu? gap: aralarında istenen boşluk."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw + gap <= bx or bx + bw + gap <= ax or
                ay + ah + gap <= by or by + bh + gap <= ay)


# --------------------------------------------------------------------------
# Üç manipülasyon türü
# --------------------------------------------------------------------------

def copy_move(host, rng, region_frac=0.15, angle=0.0, scale=1.0, max_tries=200):
    """Kopyala-yapıştır: kaynak bölge, çakışmayacak kadar uzak bir yere taşınır."""
    side = _region_side(host.shape, region_frac)
    sx, sy = _random_xy(rng, host.shape, (side, side))
    patch = host[sy:sy + side, sx:sx + side]
    warped, valid = _warp_patch(patch, angle, scale)

    for _ in range(max_tries):
        dx, dy = _random_xy(rng, host.shape, warped.shape)
        # Hedef ile kaynak arasında en az yarım bölge boşluk olsun.
        if not _boxes_overlap((sx, sy, side, side),
                              (dx, dy, warped.shape[1], warped.shape[0]),
                              gap=side // 2):
            break
    else:
        raise RuntimeError("Kaynakla çakışmayan bir hedef konum bulunamadı.")

    image, mask = _paste(host, warped, valid, dx, dy)
    mask_source = np.zeros(host.shape[:2], dtype=bool)
    mask_source[sy:sy + side, sx:sx + side] = True
    params = dict(region_side=side, src_x=sx, src_y=sy, dst_x=dx, dst_y=dy,
                  angle=angle, scale=scale)
    return ForgeryResult(image, to_mask(mask), to_mask(mask_source), params)


def removal(host, rng, region_frac=0.15, max_tries=200):
    """Silme: hedef bölge, hemen yanındaki bir parçayla örtülür.

    Gerçek hayatta bir nesne, çevresindeki doku (çimen, duvar) kopyalanarak
    örtülür. Bu yüzden kaynak, hedefin bir bölge uzunluğu kadar yanından seçilir.
    """
    side = _region_side(host.shape, region_frac)
    H, W = host.shape[:2]
    for _ in range(max_tries):
        dx, dy = _random_xy(rng, host.shape, (side, side))
        # Kaynak: hedefin sağ/sol/üst/alt komşusu (1.0-1.5 bölge uzaklıkta).
        direction = rng.integers(0, 4)
        offset = int(side * rng.uniform(1.0, 1.5))
        sx, sy = dx, dy
        if direction == 0:
            sx = dx + offset
        elif direction == 1:
            sx = dx - offset
        elif direction == 2:
            sy = dy + offset
        else:
            sy = dy - offset
        if 0 <= sx <= W - side and 0 <= sy <= H - side:
            break
    else:
        raise RuntimeError("Silme için uygun komşu bölge bulunamadı.")

    patch = host[sy:sy + side, sx:sx + side]
    valid = np.ones((side, side), dtype=bool)
    image, mask = _paste(host, patch, valid, dx, dy)
    mask_source = np.zeros(host.shape[:2], dtype=bool)
    mask_source[sy:sy + side, sx:sx + side] = True
    params = dict(region_side=side, src_x=sx, src_y=sy, dst_x=dx, dst_y=dy,
                  angle=0.0, scale=1.0)
    return ForgeryResult(image, to_mask(mask), to_mask(mask_source), params)


def splicing(host, donor, rng, region_frac=0.15):
    """Dışarıdan ekleme: bağışçı görüntüden alınan parça taşıyıcıya yapıştırılır.

    Bağışçının sıkıştırma geçmişi (Q2) bu fonksiyonu çağırmadan ÖNCE
    uygulanmış olmalıdır; bkz. generate_dataset.
    """
    side = _region_side(host.shape, region_frac)
    sx, sy = _random_xy(rng, donor.shape, (side, side))
    patch = donor[sy:sy + side, sx:sx + side]
    dx, dy = _random_xy(rng, host.shape, (side, side))
    valid = np.ones((side, side), dtype=bool)
    image, mask = _paste(host, patch, valid, dx, dy)
    params = dict(region_side=side, src_x=sx, src_y=sy, dst_x=dx, dst_y=dy,
                  angle=0.0, scale=1.0)
    empty = np.zeros(host.shape[:2], dtype=np.uint8)
    return ForgeryResult(image, to_mask(mask), empty, params)


# --------------------------------------------------------------------------
# Veri seti üretimi
# --------------------------------------------------------------------------

@dataclass
class GenerationConfig:
    """Üretim ayarları. Varsayılanlar 512x512 görüntüler için seçilmiştir."""

    region_frac: float = 0.15                    # bölge kenarı = 0.15 * kısa kenar (~77 px)
    q1_choices: tuple = (85, 90, 95)             # taşıyıcının ilk kaydı (kamera)
    q2_choices: tuple = (60, 65, 70, 75)         # bağışçı parçanın sıkıştırması
    q3_values: tuple = (90,)                     # son kayıt; dayanıklılık testinde çoğaltılır
    copy_move_variants: tuple = (                # (açı, ölçek) çiftleri
        (0.0, 1.0), (10.0, 1.0), (30.0, 1.0), (0.0, 0.9), (0.0, 1.1),
    )
    n_removal: int = 2                           # taşıyıcı başına silme örneği
    n_splicing: int = 2                          # taşıyıcı başına splicing örneği
    include_authentic: bool = True               # yanlış alarm testi için orijinaller
    extra: dict = field(default_factory=dict)


MANIFEST_FIELDS = [
    "sample_id", "kind", "host", "donor", "q1", "q2", "q3",
    "angle", "scale", "region_side", "src_x", "src_y", "dst_x", "dst_y",
    "image_path", "mask_path", "mask_source_path", "psnr_vs_authentic",
    "ssim_vs_authentic", "seed",
]


def generate_dataset(host_paths, out_dir, donor_paths=None, config=None, seed=42):
    """Taşıyıcı görüntülerden sahte örnekler üretir ve manifest.csv yazar.

    host_paths  : manipüle edilecek görüntülerin yolları
    donor_paths : splicing için bağışçı görüntüler (None ise host'lar kullanılır;
                  bir görüntü kendisine bağışçı olmaz)
    out_dir     : çıktı klasörü (images/, masks/ ve manifest.csv oluşturulur)
    seed        : rastgelelik tohumu; aynı tohum = birebir aynı veri seti
    """
    config = config or GenerationConfig()
    host_paths = [Path(p) for p in host_paths]
    donor_paths = [Path(p) for p in (donor_paths or host_paths)]
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    rows = []

    for host_path in host_paths:
        raw = read_image(host_path)
        q1 = int(rng.choice(config.q1_choices))
        host = jpeg_roundtrip(raw, q1)        # kameranın ilk JPEG kaydı
        stem = host_path.stem

        # Bu taşıyıcı için üretilecek manipülasyonların listesi.
        jobs = []
        if config.include_authentic:
            jobs.append(("authentic", {}))
        for angle, scale in config.copy_move_variants:
            jobs.append(("copy_move", {"angle": angle, "scale": scale}))
        jobs += [("removal", {})] * config.n_removal
        candidates = [d for d in donor_paths if d.resolve() != host_path.resolve()]
        if config.n_splicing and not candidates:
            raise ValueError(f"{stem} için bağışçı görüntü yok.")
        jobs += [("splicing", {})] * (config.n_splicing if candidates else 0)

        for idx, (kind, kw) in enumerate(jobs):
            donor_name, q2 = "", ""
            if kind == "authentic":
                empty = np.zeros(host.shape[:2], dtype=np.uint8)
                result = ForgeryResult(host.copy(), empty, empty,
                                       dict(region_side="", src_x="", src_y="",
                                            dst_x="", dst_y="", angle="", scale=""))
            elif kind == "copy_move":
                result = copy_move(host, rng, config.region_frac, **kw)
            elif kind == "removal":
                result = removal(host, rng, config.region_frac)
            else:  # splicing
                donor_path = candidates[int(rng.integers(0, len(candidates)))]
                q2 = int(rng.choice(config.q2_choices))
                donor = jpeg_roundtrip(read_image(donor_path), q2)
                result = splicing(host, donor, rng, config.region_frac)
                donor_name = donor_path.stem

            for q3 in config.q3_values:
                sample_id = f"{stem}_{idx:02d}_{kind}_q{q3}"
                final = jpeg_roundtrip(result.image, q3)      # sahtecinin son kaydı
                authentic_final = jpeg_roundtrip(host, q3)    # karşılaştırma için

                img_rel = Path("images") / f"{sample_id}.jpg"
                mask_rel = Path("masks") / f"{sample_id}_mask.png"
                src_rel = Path("masks") / f"{sample_id}_src.png"
                # Dosyaya yazılan JPEG, "final" ile aynı Q3 ile kodlanır.
                save_jpeg(out_dir / img_rel, result.image, q3)
                save_png(out_dir / mask_rel, result.mask)
                save_png(out_dir / src_rel, result.mask_source)

                psnr = (float("inf") if kind == "authentic" else
                        peak_signal_noise_ratio(authentic_final, final, data_range=255))
                ssim = structural_similarity(authentic_final, final,
                                             channel_axis=2, data_range=255)
                rows.append(dict(
                    sample_id=sample_id, kind=kind, host=stem, donor=donor_name,
                    q1=q1, q2=q2, q3=q3, **result.params,
                    image_path=img_rel.as_posix(), mask_path=mask_rel.as_posix(),
                    mask_source_path=src_rel.as_posix(),
                    psnr_vs_authentic=round(psnr, 3) if np.isfinite(psnr) else "inf",
                    ssim_vs_authentic=round(float(ssim), 5), seed=seed,
                ))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows
