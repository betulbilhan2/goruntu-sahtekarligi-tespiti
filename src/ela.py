"""ELA (Error Level Analysis / Hata Seviyesi Analizi) modülü.

Temel fikir
    JPEG her kayıtta 8x8 blokların frekans katsayılarını yuvarlar (kuantalama)
    ve bilgi kaybeder. Aynı sıkıştırma geçmişine sahip bölgeler, görüntü bir kez
    daha kaydedildiğinde benzer miktarda değişir. Geçmişi farklı olan bir bölge
    (ör. başka bir JPEG'den yapıştırılmış nesne) farklı miktarda değişir. ELA bu
    değişim miktarını piksel piksel ölçer ve ısı haritası olarak gösterir.

İşlem adımları
    1. Görüntü, kendi JPEG kalitesiyle yeniden sıkıştırılır (kalite dosyadaki
       kuantalama tablosundan tahmin edilir; tablo yoksa 90 kullanılır).
    2. Orijinal ile yeniden sıkıştırılmış hal arasındaki mutlak fark alınır.
    3. Fark, Gauss filtresiyle yumuşatılır (tek piksellik gürültü bastırılır).
    4. Sonuç renklendirilip görüntüye bindirilir: kırmızı = çok değişen (şüpheli).

Sistemdeki rolü
    ELA bu projede OTOMATİK BİR DEDEKTÖR DEĞİL, analiste şüpheli alanları gösteren
    bir görsel kanıt katmanıdır. Geliştirme deneylerinde doğal dokuların (bitki,
    çakıl, kiremit) da yüksek hata seviyesi ürettiği ve sabit bir eşikle güvenilir
    bir maske çıkarılamadığı görüldü. Bu yüzden ELA ikili maske üretmez; başarısı
    eşik gerektirmeyen piksel AUC ölçütüyle raporlanır (bkz. src/metrics.py).
    Otomatik tespit kopyala-yapıştır için SIFT/ORB modülüyle yapılır.

Bilinen sınırlılıklar
    - Kopyala-yapıştırda kopyalanan parça aynı sıkıştırma geçmişine sahiptir;
      ELA bölgenin içini göremez.
    - Keskin kenarlar ve yoğun dokular doğal olarak yüksek hata seviyesi verir.
    - Sıkıştırılmamış (PNG, TIFF) görüntülerde sıkıştırma geçmişi yoktur;
      yeniden boyutlandırma veya yeniden kaydetme izleri büyük ölçüde siler.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image

from .io_utils import jpeg_roundtrip, read_image


@dataclass
class ELAParams:
    """ELA ayarları (literatürdeki standart değerler)."""

    fallback_quality: int = 90      # dosyada JPEG tablosu yoksa kullanılacak kalite
    smooth_sigma: float = 2.0       # Gauss yumuşatmanın standart sapması (piksel)
    display_percentile: float = 99.5  # ısı haritasında en parlak renge karşılık gelen yüzdelik

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# JPEG kalitesinin dosyadan tahmini
# --------------------------------------------------------------------------
# JPEG dosyası, kaydedilirken kullanılan kuantalama tablolarını içinde taşır.
# Standart (IJG) parlaklık tablosu kalite faktörüne göre ölçeklenir; dosyadaki
# tabloyu her Q için ölçeklenmiş standart tabloyla karşılaştırıp en yakın Q'yu
# buluruz. Böylece ELA, görüntünün son kaydıyla aynı kalitede yapılır: hiç
# değiştirilmemiş bloklar neredeyse aynı kalır, farklı geçmişe sahip bloklar öne çıkar.

_IJG_LUMINANCE = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def _scaled_ijg_table(quality):
    """IJG standart parlaklık tablosunu verilen kaliteye göre ölçekler."""
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    table = np.floor((_IJG_LUMINANCE * scale + 50.0) / 100.0)
    return np.clip(table, 1, 255)


def estimate_jpeg_quality(path):
    """JPEG dosyasının kalite faktörünü (1-100) tahmin eder; JPEG değilse None.

    Tablolar sıralanarak karşılaştırıldığı için kütüphanenin tabloyu hangi
    sırayla (zigzag veya satır satır) verdiği sonucu etkilemez.
    """
    try:
        with Image.open(path) as im:
            tables = getattr(im, "quantization", None)
            if not tables:
                return None
            lum = np.sort(np.asarray(tables[0], dtype=np.float64))
    except OSError:
        return None
    errors = [np.abs(lum - np.sort(_scaled_ijg_table(q))).sum() for q in range(1, 101)]
    return int(np.argmin(errors)) + 1


# --------------------------------------------------------------------------
# ELA
# --------------------------------------------------------------------------

def error_level(img, quality):
    """Klasik ELA: |görüntü - JPEG_q(görüntü)|, kanalların (B, G, R) ortalaması."""
    resaved = jpeg_roundtrip(img, quality)
    diff = np.abs(img.astype(np.float32) - resaved.astype(np.float32))
    return diff.mean(axis=2)


def ela_map(img, quality, smooth_sigma=2.0):
    """Gauss ile yumuşatılmış ELA haritası (ısı haritasının ve değerlendirmenin temeli)."""
    err = error_level(img, quality)
    return cv2.GaussianBlur(err, (0, 0), smooth_sigma) if smooth_sigma > 0 else err


def ela_heatmap(img, score_map, percentile=99.5, alpha=0.5):
    """Haritayı JET renk ölçeğiyle görüntüye bindirir (mavi: az, kırmızı: çok değişim).

    Renk ölçeği her görüntüde kendi `percentile` değerine göre ayarlanır; böylece
    farklı parlaklıktaki görüntülerde de şüpheli alanlar görünür olur. Bu yüzden
    renkler görüntüler arasında mutlak olarak karşılaştırılmamalıdır.
    """
    vmax = max(float(np.percentile(score_map, percentile)), 1e-6)
    norm = np.clip(score_map / vmax, 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)


def analyze(img, params=None, quality=None):
    """Bir görüntüye ELA uygular.

    quality: yeniden sıkıştırma kalitesi; None ise params.fallback_quality.
    Dönen sözlük: error_map (ham ELA), score_map (yumuşatılmış), heatmap, quality_used
    """
    params = params or ELAParams()
    q = int(quality or params.fallback_quality)
    error_map = error_level(img, q)
    score_map = (cv2.GaussianBlur(error_map, (0, 0), params.smooth_sigma)
                 if params.smooth_sigma > 0 else error_map)
    return dict(
        error_map=error_map,
        score_map=score_map,
        heatmap=ela_heatmap(img, score_map, params.display_percentile),
        quality_used=q,
    )


def analyze_file(path, params=None):
    """Dosyadan ELA: kaliteyi JPEG tablosundan tahmin eder, yoksa yedek değeri kullanır."""
    return analyze(read_image(path), params, quality=estimate_jpeg_quality(path))
