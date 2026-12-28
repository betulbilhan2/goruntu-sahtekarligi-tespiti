"""Oranlar için güven aralığı (Wilson skor aralığı).

Neden gerekli?
 "Orijinallerin %10'unda yanlış alarm" gibi bir oran, kaç görüntüden
 hesaplandığına göre çok farklı güvenilirlikte olabilir: 20'de 2 ile 180'de 18
 aynı %10'dur ama ilki çok daha belirsizdir. %95 güven aralığı bu belirsizliği
 gösterir: "gerçek oran büyük ihtimalle bu aralıktadır".

Neden Wilson?
 Basit formül (p ± 1.96·sqrt(p(1-p)/n)) küçük örneklemde ve oran 0'a veya 1'e
 yakınken bozulur (ör. 20'de 0 için [0, 0] verir). Wilson aralığı bu
 durumlarda da anlamlı sonuç verir ve oranlar için yaygın önerilen yöntemdir.
"""

import math


def wilson_interval(k, n, z=1.96):
    """k başarı / n deneme için Wilson skor aralığı. Dönüş: (alt, üst), 0-1 arası."""
    if n <= 0:
        return float("nan"), float("nan")
    if not 0 <= k <= n:
        raise ValueError(f"0 <= k <= n olmalı (k={k}, n={n})")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def format_rate(k, n, z=1.96, digits=0):
    """Oranı aralığıyla birlikte metne çevirir, ör. '%10 [%3–30] (2/20)'."""
    if n <= 0:
        return "- (0 örnek)"
    lo, hi = wilson_interval(k, n, z)
    f = f"{{:.{digits}f}}"
    return (f"%{f.format(100 * k / n)} [%{f.format(100 * lo)}–{f.format(100 * hi)}] "
            f"({k}/{n})")
