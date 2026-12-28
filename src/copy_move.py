"""SIFT / ORB tabanlı kopyala-yapıştır (copy-move) tespiti.

Temel fikir
    Kopyalanan bir parça görüntüde iki kez bulunur. Görüntüdeki belirgin noktaların
    "parmak izlerini" (tanımlayıcı) çıkarıp görüntüyü KENDİSİYLE eşleştirirsek,
    aynı parmak izine sahip nokta çiftleri kopyalamayı ele verir. Gerçek bir
    kopyalamada bu çiftlerin hepsi aynı geometrik hareketi (kaydırma, dönme,
    ölçekleme) yapar; RANSAC bu ortak hareketi bulur ve tesadüfi eşleşmeleri eler.

Yöntem (Amerini ve ark., IEEE TIFS 2011'in sadeleştirilmiş hali)
    1. Anahtar noktalar ve tanımlayıcılar : SIFT (128 boyutlu, L2 mesafesi) veya
                                            ORB (256 bitlik, Hamming mesafesi)
    2. Kendisiyle k-NN eşleştirme         : her noktanın en yakın k komşusu
    3. g2NN oran testi                    : d_i / d_(i+1) < oran oldukça komşu i
                                            eşleşme kabul edilir (birden fazla
                                            kopyayı da yakalayabilmek için 2NN'in
                                            genelleştirilmiş hali)
    4. Yakın eşleşmeleri eleme            : birbirine çok yakın noktalar doğal
                                            olarak benzerdir, kopya sayılmaz
    5. RANSAC ile afin dönüşüm            : eşleşmelerin çoğunun uyduğu ortak hareket
                                            bulunur; bu adım birden fazla kopya için
                                            tekrarlanır
    6. Maske                              : her dönüşümün kaynak ve hedef noktalarının
                                            dışbükey zarfı doldurulup genişletilir

Sınırlılıklar
    - Düz alanlarda (gökyüzü, duvar) anahtar nokta çıkmaz; bu bölgelerden yapılan
      kopyalar kaçabilir.
    - Doğada tekrar eden yapılar (pencere sıraları, tuğla) yanlış alarm üretebilir.
    - Yöntem simetriktir: iki bölgeden hangisinin orijinal, hangisinin kopya
      olduğunu söyleyemez; ikisini birden işaretler.
"""

import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class CopyMoveParams:
    """Kopyala-yapıştır tespiti ayarları. Değerler geliştirme kümesinde seçilir."""

    detector: str = "sift"          # "sift" veya "orb"
    n_features: int = 0             # SIFT: 0 = sınırsız; ORB: 0 ise 5000
    sift_contrast: float = 0.04     # SIFT kontrast eşiği; düşükse az dokulu bölgede de nokta bulur
    ratio: float = 0.5              # g2NN oran eşiği (Amerini ve ark.: 0.5)
    k: int = 10                     # her nokta için bakılan komşu sayısı
    min_distance: float = 20.0      # eşleşen iki nokta arasındaki en küçük mesafe (px)
    ransac_thresh: float = 4.0      # RANSAC'ta bir eşleşmenin "uyumlu" sayılma toleransı (px)
    min_inliers: int = 8            # bir dönüşümün kabulü için gereken uyumlu eşleşme sayısı
    max_transforms: int = 3         # aranacak en fazla kopya (dönüşüm) sayısı
    mask_dilate: int = 15           # maskeyi genişletme çekirdeği (px)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, path):
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data.get("params", data))


# --------------------------------------------------------------------------
# 1. Anahtar noktalar ve tanımlayıcılar
# --------------------------------------------------------------------------

def extract_features(img, params):
    """Gri tonlamalı görüntüden anahtar noktaları ve tanımlayıcıları çıkarır.

    Dönüş: (noktalar N x 2, tanımlayıcılar N x D, mesafe türü)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if params.detector == "sift":
        detector = cv2.SIFT_create(nfeatures=params.n_features,
                                   contrastThreshold=params.sift_contrast)
        norm = cv2.NORM_L2
    elif params.detector == "orb":
        detector = cv2.ORB_create(nfeatures=params.n_features or 5000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Bilinmeyen dedektör: {params.detector}")
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 3:
        return np.zeros((0, 2), np.float32), None, norm
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return points, descriptors, norm


# --------------------------------------------------------------------------
# 2-4. Kendisiyle eşleştirme, g2NN, yakın eşleşmeleri eleme
# --------------------------------------------------------------------------

def knn_self(descriptors, norm, k):
    """Her tanımlayıcının, KENDİSİ HARİÇ en yakın k komşusunu bulur.

    Dönüş: komşu indeksleri (N x k) ve mesafeleri (N x k), artan mesafe sırasıyla.
    Bir noktanın kendisi her zaman en yakın komşusudur (mesafe 0); o atlanır.
    """
    n = len(descriptors)
    kk = min(k + 1, n)
    matches = cv2.BFMatcher(norm).knnMatch(descriptors, descriptors, k=kk)
    idx = np.full((n, kk - 1), -1, dtype=np.int64)
    dist = np.full((n, kk - 1), np.inf, dtype=np.float64)
    for i, ms in enumerate(matches):
        others = [m for m in ms if m.trainIdx != i][: kk - 1]
        for j, m in enumerate(others):
            idx[i, j] = m.trainIdx
            dist[i, j] = m.distance
    return idx, dist


def g2nn_pairs(points, idx, dist, ratio, min_distance):
    """g2NN oran testi ve uzaklık filtresiyle şüpheli nokta çiftlerini seçer.

    Her nokta için komşular sırayla gezilir: d_i / d_(i+1) < oran olduğu sürece
    komşu i eşleşme kabul edilir, koşul bozulunca durulur. (Yalnızca en yakın
    komşunun ikinciden belirgin şekilde yakın olduğu durumlar güvenilirdir.)
    Dönüş: tekrarsız (i, j) çiftleri, M x 2.
    """
    if idx.size == 0:
        return np.zeros((0, 2), np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = dist[:, :-1] / dist[:, 1:]
    # İki mesafe de 0 ise (birebir aynı tanımlayıcı) çok güçlü bir kopya kanıtıdır.
    ratios = np.where((dist[:, :-1] == 0) & (dist[:, 1:] == 0), 0.0, ratios)
    accepted = np.cumprod(ratios < ratio, axis=1).astype(bool)   # ilk başarısızlığa kadar
    rows, cols = np.nonzero(accepted)
    pairs = np.stack([rows, idx[rows, cols]], axis=1)
    pairs = pairs[pairs[:, 1] >= 0]
    if len(pairs) == 0:
        return np.zeros((0, 2), np.int64)
    separation = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    pairs = pairs[separation >= min_distance]
    pairs = np.sort(pairs, axis=1)                    # (i, j) ile (j, i) aynı çift
    return np.unique(pairs, axis=0) if len(pairs) else pairs


# --------------------------------------------------------------------------
# 5. RANSAC ile geometrik doğrulama
# --------------------------------------------------------------------------

def estimate_transforms(points, pairs, params):
    """Eşleşmelerin uyduğu afin dönüşümleri (kopyaları) RANSAC ile bulur.

    Bir çiftin hangi noktasının kaynak, hangisinin hedef olduğu bilinmez. Bu
    yüzden her çift iki yönüyle de RANSAC'a verilir; bir çift, iki yönünden biri
    bulunan dönüşüme uyuyorsa "uyumlu" sayılır. Bulunan dönüşümün çiftleri
    çıkarılıp işlem kalan çiftlerle tekrarlanır (birden fazla kopya için).
    """
    cv2.setRNGSeed(0)                                  # tekrarlanabilir RANSAC
    remaining = pairs.copy()
    transforms = []
    while len(transforms) < params.max_transforms and len(remaining) >= params.min_inliers:
        n = len(remaining)
        src = np.concatenate([points[remaining[:, 0]], points[remaining[:, 1]]])
        dst = np.concatenate([points[remaining[:, 1]], points[remaining[:, 0]]])
        M, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=params.ransac_thresh,
                                          maxIters=2000, confidence=0.99)
        if M is None:
            break
        inliers = inliers.ravel().astype(bool)
        forward, backward = inliers[:n], inliers[n:]
        used = forward | backward
        if used.sum() < params.min_inliers:
            break
        # Uyumlu çiftleri dönüşümün yönüne göre (kaynak -> hedef) sırala.
        oriented = np.where(forward[:, None], remaining, remaining[:, ::-1])[used]
        shift = np.linalg.norm(points[oriented[:, 1]] - points[oriented[:, 0]], axis=1)
        scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        plausible = np.median(shift) >= params.min_distance and 0.5 <= scale <= 2.0
        if plausible:
            transforms.append(dict(matrix=M, src_idx=oriented[:, 0], dst_idx=oriented[:, 1],
                                   n_inliers=int(used.sum()), scale=scale))
        remaining = remaining[~used]
    return transforms


# --------------------------------------------------------------------------
# 6. Maske
# --------------------------------------------------------------------------

def _hull_mask(shape, pts):
    mask = np.zeros(shape, np.uint8)
    if len(pts) >= 3:
        hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 255)
    return mask


def build_masks(shape, points, transforms, dilate):
    """Her dönüşümün kaynak ve hedef noktalarının dışbükey zarflarından maske üretir.

    Anahtar noktalar bölgenin içinde dağınık durduğundan zarf bölgeyi tam
    kaplamaz; genişletme (dilation) bu boşluğu kapatır.
    """
    mask_src = np.zeros(shape, np.uint8)
    mask_dst = np.zeros(shape, np.uint8)
    for t in transforms:
        mask_src |= _hull_mask(shape, points[t["src_idx"]])
        mask_dst |= _hull_mask(shape, points[t["dst_idx"]])
    if dilate > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        mask_src = cv2.dilate(mask_src, kernel)
        mask_dst = cv2.dilate(mask_dst, kernel)
    return mask_src, mask_dst


# --------------------------------------------------------------------------
# Ana fonksiyon ve görselleştirme
# --------------------------------------------------------------------------

def detect_copy_move(img, params=None, features=None):
    """Görüntüde kopyala-yapıştır arar.

    features: (noktalar, tanımlayıcılar, mesafe türü) önceden hesaplandıysa
              verilebilir (ayar sırasında hız için).
    Dönüş sözlüğü: mask (birleşik, 0/255), mask_src, mask_dst, is_forged,
    transforms, points, pairs, n_keypoints, n_matches, seconds
    """
    params = params or CopyMoveParams()
    t0 = time.perf_counter()
    points, descriptors, norm = features or extract_features(img, params)
    if descriptors is None:
        pairs, transforms = np.zeros((0, 2), np.int64), []
    else:
        idx, dist = knn_self(descriptors, norm, params.k)
        pairs = g2nn_pairs(points, idx, dist, params.ratio, params.min_distance)
        transforms = estimate_transforms(points, pairs, params)
    mask_src, mask_dst = build_masks(img.shape[:2], points, transforms, params.mask_dilate)
    return dict(
        mask=mask_src | mask_dst, mask_src=mask_src, mask_dst=mask_dst,
        is_forged=bool(transforms), transforms=transforms, points=points, pairs=pairs,
        n_keypoints=len(points), n_matches=len(pairs),
        seconds=time.perf_counter() - t0,
    )


_COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0)]   # sarı, mor, yeşil (BGR)


def draw_result(img, result, max_lines=150, alpha=0.35):
    """Bulunan kopyaları çizer: eşleşme çizgileri + kırmızı maske bindirmesi."""
    out = img.copy()
    red = np.zeros_like(out)
    red[..., 2] = 255
    m = result["mask"] > 0
    out[m] = cv2.addWeighted(out, 1 - alpha, red, alpha, 0)[m]
    points = result["points"]
    for t_i, t in enumerate(result["transforms"]):
        color = _COLORS[t_i % len(_COLORS)]
        step = max(1, len(t["src_idx"]) // max_lines)
        for s, d in zip(t["src_idx"][::step], t["dst_idx"][::step]):
            p, q = tuple(map(int, points[s])), tuple(map(int, points[d]))
            cv2.line(out, p, q, color, 1, cv2.LINE_AA)
            cv2.circle(out, p, 3, color, -1)
            cv2.circle(out, q, 3, color, 1)
    return out
