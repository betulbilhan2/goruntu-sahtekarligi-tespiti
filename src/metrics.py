"""Başarı ölçütleri: piksel düzeyi ve görüntü düzeyi.

Piksel düzeyi (maske ne kadar doğru?)
    TP: sahte olup sahte denen piksel      FP: temiz olup sahte denen piksel
    FN: sahte olup kaçırılan piksel
    Precision = TP / (TP + FP)   "sahte dediklerimin ne kadarı gerçekten sahte?"
    Recall    = TP / (TP + FN)   "gerçek sahte piksellerin ne kadarını buldum?"
    F1        = 2TP / (2TP + FP + FN)  ikisinin dengeli birleşimi
    IoU       = TP / (TP + FP + FN)    tahmin ile gerçeğin örtüşme oranı

    Orijinal (sahte bölgesi olmayan) görüntülerde F1 tanımsızdır. Bu durumda
    yaygın bir kural kullanılır: boş maske tahmin edildiyse F1 = IoU = 1,
    herhangi bir piksel işaretlendiyse 0. Böylece yanlış alarmlar da puana yansır.

Görüntü düzeyi (görüntü sahte mi?)
    Maskede en az bir piksel varsa görüntü "sahte" sayılır.

Eşiksiz ölçüt (ısı haritaları için): piksel AUC
    Rastgele seçilen bir sahte pikselin, rastgele seçilen bir temiz pikselden
    daha yüksek skor alma olasılığı. 0.5 = yazı tura (harita hiçbir bilgi
    taşımıyor), 1.0 = kusursuz ayrım. Eşik seçmeyi gerektirmediği için ELA gibi
    yalnızca ısı haritası üreten yöntemleri değerlendirmek için kullanılır.
"""

import numpy as np
from scipy.stats import rankdata


def pixel_auc(score_map, gt_mask):
    """Isı haritasının sahte pikselleri temiz piksellerden ne kadar iyi ayırdığı (AUC).

    Eşit skorlar ortalama sıra ile ele alınır (Mann-Whitney U istatistiği).
    Gerçek maske boşsa veya tamamen doluysa tanımsızdır (NaN döner).
    """
    scores = np.asarray(score_map, dtype=np.float64).ravel()
    gt = (np.asarray(gt_mask) > 0).ravel()
    n_pos, n_neg = int(gt.sum()), int((~gt).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[gt].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pixel_scores(pred_mask, gt_mask):
    """Tek bir görüntü için piksel düzeyi ölçütler."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Maske boyutları farklı: {pred.shape} ve {gt.shape}")
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))

    if not gt.any():                       # orijinal görüntü
        perfect = float(not pred.any())
        return dict(tp=tp, fp=fp, fn=fn, precision=np.nan, recall=np.nan,
                    f1=perfect, iou=perfect)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1, iou=iou)


def image_level(predicted_forged, actually_forged):
    """Görüntü düzeyi karışıklık matrisi ve ölçütleri.

    predicted_forged, actually_forged: aynı uzunlukta True/False listeleri
    """
    pred = np.asarray(predicted_forged, dtype=bool)
    true = np.asarray(actually_forged, dtype=bool)
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    tn = int(np.sum(~pred & ~true))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    accuracy = (tp + tn) / max(len(pred), 1)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
                f1=f1, accuracy=accuracy)
