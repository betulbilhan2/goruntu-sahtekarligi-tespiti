"""Görüntü okuma/yazma ve JPEG sıkıştırma yardımcıları.

Projenin tamamında OpenCV kullanılır. OpenCV renkli görüntüleri
BGR sırasıyla (Mavi, Yeşil, Kırmızı) tutar; tutarlılık için her yerde
bu sıra korunur. Yalnızca ekranda gösterirken RGB'ye çevrilir.
"""

from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    """Görüntüyü 3 kanallı (BGR), 8 bitlik bir NumPy dizisi olarak okur.

    Gri tonlamalı bir dosya gelse bile 3 kanala çevrilir; böylece
    sonraki adımlar her zaman aynı biçimde veri alır.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return img


def jpeg_roundtrip(img, quality):
    """Görüntüyü bellekte JPEG olarak kaydedip geri açar.

    Diske dosya yazmadan "JPEG olarak kaydet ve tekrar aç" işlemini
    taklit eder. JPEG kayıplı olduğu için dönen görüntü girdiden biraz
    farklıdır. Bu fark, hem sıkıştırma geçmişini simüle etmek hem de
    ELA'nın kendisi için kullanılır.

    quality: 1-100 arası JPEG kalite faktörü (Q). Yüksek Q = az kayıp.
    """
    if not 1 <= int(quality) <= 100:
        raise ValueError(f"JPEG kalitesi 1-100 arasında olmalı, gelen: {quality}")
    ok, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG kodlama başarısız oldu.")
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def save_jpeg(path, img, quality):
    """Görüntüyü verilen kalite faktörüyle JPEG dosyası olarak kaydeder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"JPEG kaydedilemedi: {path}")


def save_png(path, img):
    """Görüntüyü kayıpsız PNG olarak kaydeder (maskeler için kullanılır)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"PNG kaydedilemedi: {path}")


def bgr_to_rgb(img):
    """Matplotlib ile göstermek için BGR görüntüyü RGB'ye çevirir."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --- POSIX cksum ---------------------------------------------------------
# USC-SIPI, indirilen dosyaların bozulmadığını doğrulamak için Unix "cksum"
# programının ürettiği değerleri yayımlar. Aşağıdaki fonksiyon aynı değeri
# Python'da hesaplar; böylece indirilen görüntünün resmi dosyayla birebir
# aynı olduğunu kanıtlayabiliriz.

def _build_cksum_table():
    poly = 0x04C11DB7
    table = []
    for i in range(256):
        crc = i << 24
        for _ in range(8):
            crc = ((crc << 1) ^ poly) if crc & 0x80000000 else (crc << 1)
        table.append(crc & 0xFFFFFFFF)
    return table


_CKSUM_TABLE = _build_cksum_table()


def posix_cksum(path):
    """Dosyanın POSIX `cksum` değerini döndürür (Unix'teki `cksum` ile aynı)."""
    crc = 0
    length = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 16):
            length += len(chunk)
            for byte in chunk:
                crc = ((crc << 8) & 0xFFFFFFFF) ^ _CKSUM_TABLE[((crc >> 24) ^ byte) & 0xFF]
    # Standarda göre dosya uzunluğu da hesaba katılır.
    n = length
    while n:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CKSUM_TABLE[((crc >> 24) ^ (n & 0xFF)) & 0xFF]
        n >>= 8
    return (~crc) & 0xFFFFFFFF


def to_mask(binary_array):
    """True/False (veya 0/1) diziyi 0/255 değerli 8 bitlik maskeye çevirir."""
    return (np.asarray(binary_array) > 0).astype(np.uint8) * 255
