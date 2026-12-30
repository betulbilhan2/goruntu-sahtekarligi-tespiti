# Görüntü İşleme ve ELA Tabanlı Dijital Görüntü Sahtekarlığı Tespit Sistemi

YMH463 dönem projesi  
Betül Bilhan  
Fırat Üniversitesi, Teknoloji Fakültesi, Yazılım Mühendisliği Bölümü

Bu sistem, fotoğraflardaki manipülasyonları klasik görüntü işleme yöntemleriyle inceler. Makine öğrenmesi ve eğitim aşaması yoktur.

| Manipülasyon | Yöntem | Çıktı |
|---|---|---|
| Kopyala-yapıştır | SIFT / ORB + g2NN + RANSAC | Karar ve maske |
| Silme (aynı görüntüden parçayla örtme) | SIFT / ORB + g2NN + RANSAC | Karar ve maske |
| Dışarıdan ekleme (splicing) | ELA (Hata Seviyesi Analizi) | Isı haritası (karar vermez) |

## Örnek çıktı

Telefonla çekilmiş bir fotoğrafta öndeki zambak kopyalanıp aynı fotoğrafın sağ üstüne yapıştırıldı. Bu fotoğraf veri setinden değildir ve sonuç tablolarına dahil edilmemiştir.

| Yüklenen görüntü | SIFT | ORB | ELA |
|:---:|:---:|:---:|:---:|
| ![Kopya eklenmiş zambak fotoğrafı](docs/images/lilyum_girdi.png) | ![SIFT eşleşmeleri ve kırmızı maske](docs/images/lilyum_sift.png) | ![ORB eşleşmeleri ve kırmızı maske](docs/images/lilyum_orb.png) | ![ELA ısı haritası](docs/images/lilyum_ela.png) |
| Sahte fotoğraf | Kopya bulundu: 1 bölge çifti, 28 uyumlu eşleşme | Kopya bulundu: 2 bölge çifti, 70 ve 7 uyumlu eşleşme | Kopya öne çıkmıyor |

Çizgiler eşleşen noktaları, kırmızı alan sistemin maskesini gösterir. ELA'da kopya belirgin değildir, çünkü yapıştırılan parça aynı fotoğraftan gelir ve sıkıştırma geçmişi aynıdır.

## Veri seti

### Kaynak: CoMoFoD (internetten alındı)

- **Bağlantı:** https://www.vcl.fer.hr/comofod/
- **İndirme sayfası:** https://www.vcl.fer.hr/comofod/download.html ("small" sürümü, `comofod_small.rar`, yaklaşık 3,2 GB)
- **Kaynak gösterimi:** D. Tralic, I. Zupancic, S. Grgic, M. Grgic, "CoMoFoD - New database for copy-move forgery detection," Proc. ELMAR-2013, pp. 49-54, 2013.

Veri seti bu repoya **dahil değildir**; yukarıdaki bağlantıdan indirilir.

"small" sürümünde 512x512 piksellik 200 görüntü kimliği (001-200) vardır. Projede her kimlikten üç dosya kullanıldı:

| Dosya | İçerik | Kullanım |
|---|---|---|
| `NNN_O.png` | Orijinal görüntü | Yanlış alarm ölçümü ve kontrollü örnek üretimi |
| `NNN_F.png` | Elle hazırlanmış kopyala-yapıştır sahtesi | Tespit ölçümü |
| `NNN_B.png` | Doğru maske | Maske kalitesi ölçümü |

Sahteler beş gruba ayrılır: öteleme, döndürme, ölçekleme, bozma ve birleşik. Veri setindeki son işlemli kopyalar (JPEG, bulanıklık, gürültü vb.) kullanılmadı.

### Geliştirme / test ayrımı

200 kimlik, sabit tohumla (42) 20 geliştirme ve 180 test kimliğine ayrıldı. Listeler `splits/` klasöründedir. Ayarlar yalnızca geliştirme kümesinde seçildi ve testte değiştirilmedi.

### CoMoFoD'dan kodla üretilen kontrollü örnekler

CoMoFoD'da silme ve dışarıdan ekleme örneği yoktur. Bu yüzden her orijinalden 10 örnek, `scripts/generate_forgeries.py` ile üretildi: 1 orijinal, 5 kopyala-yapıştır (0°, 10°, 30°, ölçek 0,9 ve 1,1), 2 silme ve 2 dışarıdan ekleme. Geliştirmede 200, testte 1800 örnek vardır.

Bunlar ayrı toplanmış bir veri seti değildir. Tohum sabit olduğu için aşağıdaki komutlarla CoMoFoD'dan yeniden üretilir.

## Klasör yapısı

```
goruntu-sahtekarligi-tespiti/
├── src/
│   ├── io_utils.py     görüntü okuma/yazma, JPEG kaydı
│   ├── forgery.py      kontrollü örnek ve doğru maske üretimi
│   ├── ela.py          ELA ısı haritası, JPEG kalite tahmini
│   ├── copy_move.py    SIFT/ORB + g2NN + RANSAC
│   ├── metrics.py      kesinlik, duyarlılık, F1, IoU, AUC
│   ├── stats.py        Wilson güven aralığı
│   ├── evaluation.py   test değerlendirmesi
│   └── demo.py         Gradio arayüzü
├── scripts/            komut satırından çalışan adımlar
├── notebooks/          Colab notebook'ları (02-05b çıktılarıyla)
├── configs/            seçilen SIFT ve ORB ayarları
├── splits/             geliştirme / test listeleri
├── results/            özet sonuç tabloları
├── tests/              otomatik testler
├── docs/images/        README görselleri
└── requirements.txt
```

## Çalıştırma

### Google Colab

1. Bu klasörün içeriğini Drive'da `MyDrive/goruntu_isleme_proje/forgery-detection/` altına koyun.
2. `comofod_small.rar` dosyasını aynı yerde `data/comofod/` klasörüne koyun.
3. Notebook'ları sırayla çalıştırın:

| Notebook | İçerik |
|---|---|
| `01_kurulum_ve_veri` | Kurulum, veri ayrımı, geliştirme örneklerinin üretimi |
| `02_ela` | ELA ısı haritaları ve değerlendirmesi |
| `03_copy_move` | SIFT/ORB ayar seçimi ve adım adım gösterim |
| `04_demo` | Canlı demo arayüzü |
| `05_deneyler` | Test sonuçları (yaklaşık 1,5 saat) |
| `05b_sahne_kontrolu` | Yanlış alarmların sahnelere dağılımı |

### Komut satırı

```bash
pip install -r requirements.txt
python scripts/prepare_comofod.py --archive comofod_small.rar --data-dir data

# Geliştirme: örnek üretimi, ELA, ayar seçimi
python scripts/generate_forgeries.py --hosts-list splits/comofod_dev_originals.txt --out data/generated/dev --seed 42
python scripts/evaluate_ela.py --data data/generated/dev --out results/ela_dev.csv
python scripts/tune_copy_move.py --dev data/generated/dev --comofod-dir data/comofod --comofod-ids splits/comofod_dev_ids.txt

# Test
python scripts/list_test_originals.py --comofod-dir data/comofod --splits-dir splits
python scripts/generate_forgeries.py --hosts-list splits/comofod_test_originals.txt --out data/generated/test --seed 42
python scripts/evaluate_test.py --detectors sift orb
python scripts/evaluate_ela.py --data data/generated/test --out results/ela_test.csv

# Otomatik testler (veri seti gerekmez)
python -m pytest -q
```

`.rar` arşivini açmak için `unrar` gerekir. Demo için ayrıca `pip install gradio` gerekir; `04_demo` bunu kendisi kurar.

## Sonuç özeti (CoMoFoD testi, 180 sahte + 180 orijinal)

| Ölçüt | SIFT | ORB |
|---|---|---|
| Tespit oranı | %78 | %79 |
| Yanlış alarm oranı | %21 | %43 |
| Doğruluk | 0,789 | 0,681 |
| F1-skor (görüntü) | 0,788 | 0,713 |
| F1 (piksel) | 0,508 | 0,292 |

ELA'nın kontrollü testteki ortalama piksel AUC değeri 0,55-0,62 aralığındadır (0,5 = bilgi yok). Bu yüzden kararı SIFT verir, ELA görsel kanıt olarak sunulur.

## Yöntem kaynağı

I. Amerini, L. Ballan, R. Caldelli, A. Del Bimbo, G. Serra, "A SIFT-based forensic method for copy-move attack detection and transformation recovery," IEEE TIFS, vol. 6, no. 3, pp. 1099-1110, 2011.
