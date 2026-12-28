"""Canlı demo: tek bir görüntüyü uçtan uca analiz eder ve Gradio arayüzünü kurar.

Akış (her yüklenen görüntü için)
 1. Dosya olduğu gibi okunur. JPEG ise kalite faktörü dosyanın kuantalama
    tablosundan tahmin edilir (ELA bu kaliteyle yapılır).
 2. ELA, görüntünün ORİJİNAL çözünürlüğünde hesaplanır. Küçültme 8x8 JPEG
    blok yapısını bozar ve sıkıştırma izlerini siler; bu yüzden ELA'dan önce
    hiçbir değişiklik yapılmaz. Isı haritası yalnızca gösterim için küçültülür.
 3. Kopyala-yapıştır tespiti (SIFT, istenirse ORB) uzun kenarı en fazla
    `max_side` piksel olacak şekilde küçültülmüş kopyada yapılır. SIFT'in süresi
    nokta sayısıyla karesel artar (12 MP'lik bir telefon fotoğrafında dakikalar
    sürebilir) ve ayarlar 512x512 CoMoFoD görüntülerinde seçilmiştir; analiz
    boyutunu bu ölçeğe yakın tutmak hem hızı hem tutarlılığı korur.
 4. Karar yalnızca SIFT'ten gelir. ELA otomatik karar vermez, görsel kanıttır.

Neden Gradio'da gr.Image değil gr.File?
 gr.Image yüklenen görüntüyü kendi önbelleğine yeniden kaydeder (JPEG'i
 yeniden sıkıştırır). Bu, ELA'nın ölçtüğü sıkıştırma geçmişini değiştirir.
 gr.File dosyayı bayt bayt olduğu gibi verir.
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .copy_move import CopyMoveParams, detect_copy_move, draw_result
from .ela import analyze as ela_analyze, estimate_jpeg_quality
from .io_utils import bgr_to_rgb, read_image

DEFAULT_MAX_SIDE = 768


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------

def file_info(path):
    """Dosya biçimi, boyut ve (JPEG ise) tahmini kalite."""
    path = Path(path)
    fmt = None
    try:
        with Image.open(path) as im:
            fmt = im.format
    except OSError:
        pass
    return dict(name=path.name, format=fmt or path.suffix.lstrip(".").upper() or "?",
                size_kb=path.stat().st_size / 1024, jpeg_quality=estimate_jpeg_quality(path))


def resize_max_side(img, max_side):
    """Uzun kenarı max_side'dan büyükse orantılı küçültür; küçük görüntüye dokunmaz.

    Dönüş: (görüntü, ölçek) — ölçek = analiz boyutu / orijinal boyut (<= 1).
    """
    h, w = img.shape[:2]
    factor = min(1.0, max_side / max(h, w)) if max_side else 1.0
    if factor >= 1.0:
        return img, 1.0
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), factor


def describe_transform(t, points, factor=1.0):
    """RANSAC'ın bulduğu afin dönüşümü okunur hale getirir.

    Kaynak/hedef yönü belirsiz olduğundan dönme açısının mutlak değeri ve
    ölçeğin 1'den büyük hali (ör. 0.90 yerine 1.11) verilir. Kayma, uyumlu
    nokta çiftlerinin medyan yer değiştirmesidir (matrisin öteleme terimi
    değil: dönme varken o terim bölgenin değil (0,0) noktasının hareketidir)
    ve orijinal görüntünün pikseline çevrilir.
    """
    M = t["matrix"]
    angle = abs(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    scale = t["scale"]
    moves = points[t["dst_idx"]] - points[t["src_idx"]]
    shift = float(np.median(np.linalg.norm(moves, axis=1))) / factor
    return dict(n_inliers=t["n_inliers"], angle_deg=round(angle, 1),
                scale=round(max(scale, 1 / scale), 2), shift_px=round(shift))


# --------------------------------------------------------------------------
# Analiz
# --------------------------------------------------------------------------

@dataclass
class DemoResult:
    info: dict
    analysis_size: tuple            # (genişlik, yükseklik) — SIFT/ORB'nin çalıştığı boyut
    factor: float                   # analiz boyutu / orijinal boyut
    original_rgb: np.ndarray        # gösterim için (analiz boyutunda)
    ela_rgb: np.ndarray             # ELA ısı haritası (analiz boyutunda gösterim)
    ela_quality: int
    sift: dict
    sift_rgb: np.ndarray
    orb: dict = None
    orb_rgb: np.ndarray = None
    transforms: list = field(default_factory=list)


def analyze_upload(path, sift_params, orb_params=None, max_side=DEFAULT_MAX_SIDE,
                   ela_params=None):
    """Yüklenen bir dosyayı ELA + SIFT (+ isteğe bağlı ORB) ile analiz eder."""
    info = file_info(path)
    img = read_image(path)
    info.update(width=img.shape[1], height=img.shape[0])

    ela = ela_analyze(img, ela_params, quality=info["jpeg_quality"])

    small, factor = resize_max_side(img, max_side)
    size = (small.shape[1], small.shape[0])
    ela_small = ela["heatmap"] if factor == 1.0 else cv2.resize(ela["heatmap"], size,
                                                                interpolation=cv2.INTER_AREA)
    sift = detect_copy_move(small, sift_params)
    res = DemoResult(info=info, analysis_size=size, factor=factor,
                     original_rgb=bgr_to_rgb(small), ela_rgb=bgr_to_rgb(ela_small),
                     ela_quality=ela["quality_used"], sift=sift,
                     sift_rgb=bgr_to_rgb(draw_result(small, sift)),
                     transforms=[describe_transform(t, sift["points"], factor)
                                 for t in sift["transforms"]])
    if orb_params is not None:
        res.orb = detect_copy_move(small, orb_params)
        res.orb_rgb = bgr_to_rgb(draw_result(small, res.orb))
    return res


# --------------------------------------------------------------------------
# Metin çıktıları (Türkçe)
# --------------------------------------------------------------------------

def verdict_markdown(res):
    """Kullanıcıya gösterilen karar ve açıklama metni."""
    info = res.info
    lines = []
    if res.sift["is_forged"]:
        n = len(res.transforms)
        lines.append(f"## SONUÇ: Kopyala-yapıştır izi BULUNDU ({n} bölge çifti)")
        lines.append("SIFT, görüntüde aynı geometrik hareketi yapan eşleşen nokta grupları buldu. "
                     "Kırmızı alanlar kopyalanan bölgeyi ve yapıştırıldığı yeri **birlikte** gösterir "
                     "(yöntem hangisinin orijinal olduğunu ayırt edemez).")
        for i, t in enumerate(res.transforms, 1):
            lines.append(f"- Bölge çifti {i}: {t['n_inliers']} uyumlu eşleşme, "
                         f"kayma ≈ {t['shift_px']} px, dönme ≈ {t['angle_deg']}°, ölçek ≈ {t['scale']}")
    else:
        lines.append("## SONUÇ: Kopyala-yapıştır izi bulunamadı")
        lines.append("Bu, görüntünün orijinal olduğunu **kanıtlamaz**: başka bir görüntüden ekleme "
                     "(splicing) SIFT'in kapsamı dışındadır, düz alanlardan yapılan kopyalar da kaçabilir. "
                     "Dışarıdan ekleme şüphesi için ELA haritasına bakın.")

    lines.append("### ELA ısı haritası nasıl okunur?")
    if info["jpeg_quality"] is None:
        lines.append(f"**Uyarı:** Dosya JPEG değil ({info['format']}). Sıkıştırma geçmişi olmadığı için "
                     f"ELA haritası yorumlanmamalıdır (yeniden sıkıştırma kalitesi varsayılan "
                     f"{res.ela_quality} alındı).")
    else:
        lines.append(f"Dosya JPEG, tahmini kalite Q≈{info['jpeg_quality']}; ELA bu kaliteyle yapıldı.")
    lines.append("Kırmızı = yeniden sıkıştırıldığında çok değişen alanlar. ELA otomatik karar vermez: "
                 "bitki, yazı ve keskin kenarlar gibi doğal dokular da kırmızı görünür. Çevresinden "
                 "belirgin şekilde farklı, sınırları düzgün bir leke dışarıdan eklenmiş bir parçaya "
                 "işaret edebilir. Kopyala-yapıştırda parça aynı görüntüden geldiği için ELA genelde iz göstermez.")

    resized = (f"analiz için {res.analysis_size[0]}×{res.analysis_size[1]} boyutuna küçültüldü"
               if res.factor < 1 else "küçültülmeden analiz edildi")
    lines.append(f"<sub>Dosya: {info['name']} · {info['format']} · {info['width']}×{info['height']} · "
                 f"{info['size_kb']:.0f} KB · SIFT/ORB {resized}; ELA orijinal çözünürlükte.</sub>")
    return "\n\n".join(lines)


def details_rows(res):
    """SIFT / ORB özet tablosu satırları."""
    rows = []
    for name, out in [("SIFT (karar)", res.sift), ("ORB (karşılaştırma)", res.orb)]:
        if out is None:
            continue
        rows.append([name, "kopya bulundu" if out["is_forged"] else "kopya yok",
                     out["n_keypoints"], out["n_matches"],
                     ", ".join(str(t["n_inliers"]) for t in out["transforms"]) or "-",
                     round(out["seconds"], 2)])
    return rows


DETAIL_HEADERS = ["Yöntem", "Sonuç", "Anahtar nokta", "g2NN eşleşme",
                  "Uyumlu eşleşme (bölge başına)", "Süre (sn)"]

LIMITS_MD = """
**Sistem en iyi şu koşullarda çalışır:** JPEG fotoğraf, aynı görüntü içinde kopyala-yapıştır (nesne çoğaltma veya bir nesnenin üstünü komşu bir parçayla kapatma).

**Bilinen sınırlar**
- **Dışarıdan ekleme (splicing):** SIFT kopya aradığı için yakalamaz; yalnızca ELA haritası ipucu verebilir.
- **Düz alanlar** (gökyüzü, duvar): anahtar nokta çıkmadığı için bu alanlardan yapılan kopyalar kaçabilir.
- **Tekrar eden yapılar** (pencere sıraları, tuğla, kiremit): yanlış alarm üretebilir.
- **WhatsApp / ekran görüntüsü / yeniden boyutlandırma:** görüntüyü yeniden sıkıştırır veya ölçekler; ELA izlerini büyük ölçüde siler.
- Geliştirme kümesinde SIFT: tespit oranı %90, orijinal görüntülerde yanlış alarm 20'de 2 (test sonuçları raporda).
"""


# --------------------------------------------------------------------------
# Gradio arayüzü
# --------------------------------------------------------------------------

def build_app(sift_params, orb_params=None, examples=None, max_side=DEFAULT_MAX_SIDE):
    """Gradio Blocks arayüzünü kurar (gradio yalnızca burada içe aktarılır)."""
    import gradio as gr

    def run(path, use_orb):
        if not path:
            raise gr.Error("Önce bir görüntü dosyası yükleyin.")
        try:
            res = analyze_upload(path, sift_params, orb_params if use_orb else None, max_side)
        except FileNotFoundError:
            raise gr.Error("Görüntü okunamadı. JPEG veya PNG yükleyin "
                           "(iPhone HEIC dosyalarını önce JPEG'e çevirin).")
        return (verdict_markdown(res), res.original_rgb, res.sift_rgb, res.ela_rgb,
                res.orb_rgb, details_rows(res))

    with gr.Blocks(title="Görüntü Sahteciliği Tespiti") as app:
        gr.Markdown("# Dijital Görüntü Sahteciliği Tespiti: ELA + SIFT/ORB\n"
                    "Bir görüntü yükleyin. Sistem **kopyala-yapıştır** izlerini SIFT ile otomatik arar "
                    "ve **ELA** ile sıkıştırma farklılıklarını ısı haritası olarak gösterir. "
                    "Eğitim veya yapay zekâ modeli kullanılmaz; klasik görüntü işleme yöntemleridir.")
        with gr.Row():
            with gr.Column(scale=1):
                file_in = gr.File(label="Görüntü (JPEG önerilir)", file_types=["image"],
                                  type="filepath")
                use_orb = gr.Checkbox(label="ORB ile karşılaştır (daha hızlı, daha az dayanıklı)",
                                      value=False)
                btn = gr.Button("Analiz et", variant="primary")
                if examples:
                    gr.Examples(examples=[[p] for p in examples], inputs=[file_in],
                                label="Hazır örnekler")
                with gr.Accordion("Sistem nerede çalışır, nerede zorlanır?", open=False):
                    gr.Markdown(LIMITS_MD)
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                with gr.Row():
                    orig_out = gr.Image(label="Yüklenen görüntü", type="numpy", format="png",
                                        interactive=False)
                    sift_out = gr.Image(label="SIFT: kopya bölgeler (kırmızı) ve eşleşmeler",
                                        type="numpy", format="png", interactive=False)
                with gr.Row():
                    ela_out = gr.Image(label="ELA ısı haritası (kırmızı = çok değişen)",
                                       type="numpy", format="png", interactive=False)
                    orb_out = gr.Image(label="ORB (işaretliyse)", type="numpy", format="png",
                                       interactive=False)
                table = gr.Dataframe(headers=DETAIL_HEADERS, label="Ayrıntılar", interactive=False)
        btn.click(run, inputs=[file_in, use_orb],
                  outputs=[verdict, orig_out, sift_out, ela_out, orb_out, table])
    return app
