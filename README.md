# Klasik Görüntü İşleme ile Mikroskobik Görüntülerde Hücre Sayımı

Yüksek lisans Görüntü İşleme dersi ara sınav projesi. Fluo-N2DH-GOWT1 floresan mikroskopi sekanslarında
**yalnızca klasik görüntü işleme** (derin öğrenme yok) kullanılarak hücreler segmente edilir ve sayılır.
Yoğunluk dönüşümleri, filtreler, segmentasyon ve morfolojik işlemler kontrollü deneylerle karşılaştırılır.
En uygun pipeline doğrulama verisiyle seçilir. Bağımsız test karelerinde baseline (Otsu + bağlı bileşen)
ile karşılaştırılır ve zamansal sayım analizi yapılır.

## Veri seti

- Cell Tracking Challenge, **Fluo-N2DH-GOWT1**, eğitim arşivi (GFP-GOWT1 fare embriyonik kök hücreleri)
- Sayfa: https://celltrackingchallenge.net/2d-datasets/
- İndirme: https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip
- Notebook arşivi otomatik olarak `data/` klasörüne indirir. Elle indirirseniz `data/Fluo-N2DH-GOWT1/01`, `.../02`,
  `.../01_GT/TRA`, `.../02_GT/TRA` olacak şekilde açın. Başka bir konum için `CELL_DATA_ROOT` ortam değişkenini kullanın.
- Veri seti ve ondan üretilen görüntüler bu repoya **yüklenmez** (`.gitignore`).

## Random seed

`seed = öğrenci numarasının son 5 hanesi + 2026 = 29017 + 2026 = 31043` (`cell_counting.py`, CONFIG bölümü)

| Grup | Kaynak | Sayı | Kural |
|---|---|---|---|
| Geliştirme | Sekans 01 | 10 | doğrulama karelerinden en az 5 kare uzak |
| Doğrulama | Sekans 01 | 5 | rastgele |
| Test | Sekans 02 | 15 | 3 blok × 5 ardışık kare, bloklar arası ≥ 5 kare boşluk |

## Kurulum ve çalıştırma

### Yerel Jupyter (önerilen)
```bash
git clone https://github.com/ozlembid/goruntu-isleme-midterm.git
cd goruntu-isleme-midterm
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook main.ipynb
```

### Google Colab
1. Colab'da File → Open notebook → GitHub sekmesi → `ozlembid/goruntu-isleme-midterm` → `main.ipynb`.
2. Hücreleri sırayla çalıştırın. İlk hücre repoyu klonlar ve gereksinimleri kurar.

## Çalıştırma sırası

`main.ipynb` hücreleri yukarıdan aşağıya çalıştırılır. Her bölüm ödevin ilgili bölümüne karşılık gelir:

| Notebook bölümü | Ne yapar | Ürettiği dosya |
|---|---|---|
| 1-2 | veri indirme, ön inceleme | `results/dataset_overview.csv`, histogram grafikleri |
| 3 | seed ile kare seçimi | `selected_frames.csv` |
| 4 | geliştirme+doğrulama referans sayıları (TRA) | `results/reference_counts_devval.csv` |
| 5-10 | baseline + kontrollü deneyler + 3 aday pipeline | `experiments.csv`, `results/experiments_per_image.csv`, `results/candidates.json` |
| 11 | doğrulama, nihai seçim, kilitleme | `validation_results.csv`, `final_pipeline.json` |
| 12 | **referans okunmadan** test tahmini | `test_predictions_locked.csv` |
| — | 🔒 **ayrı GitHub commit'i** (aşağıya bakın) | |
| 13 | test metrikleri | `test_results.csv`, `results/test_summary.csv` |
| 14 | zamansal analiz | `results/fig5_temporal_counts.png` |
| — | rapor tabloları | `results/report_tables.md` |

## Repo yapısı

```
README.md                      bu dosya
requirements.txt               Python kütüphaneleri
main.ipynb                     bütün adımları çalıştıran notebook
cell_counting.py               projenin bütün kodu (tek dosya)
selected_frames.csv            ┐
experiments.csv                │
validation_results.csv         │ ödevin istediği sonuç dosyaları
final_pipeline.json            │ (notebook çalışınca oluşur)
test_predictions_locked.csv    │
test_results.csv               ┘
results/                       ek CSV'ler ve grafikler (notebook çalışınca oluşur)
```

### Test güvenliği (kilit commit'i)
Bölüm 12 bittikten sonra, Bölüm 13'ü çalıştırmadan önce kilit dosyaları (`final_pipeline.json`,
`test_predictions_locked.csv` ve diğer sonuçlar) **ayrı bir commit** ile GitHub'a gönderilir. Colab'da notebook bu dosyaları
`kilit_dosyalari.zip` olarak indirir; repo sayfasında Add file → Upload files ile yüklenir. Yerel ortamda:
```bash
git add -A && git commit -m "Kilit: nihai pipeline ve test tahminleri (test referansları okunmadan)" && git push
```
`test_predictions_locked.csv` içinde `final_pipeline.json` dosyasının SHA-256 özeti saklanır. Bölüm 13, JSON
sonradan değiştirilmişse çalışmayı reddeder. Kilitli tahmin dosyası varken Bölüm 12 yeniden çalıştırılamaz.

## Yöntem özeti

- **Baseline:** uint8 → Otsu eşiği → 8-komşuluk bağlı bileşen etiketleme → (geliştirme verisinde seçilen) min. alan eşiği → sayım.
- **Kontrollü deneyler:** Aşamalı tasarım. Her aşamada yalnızca bir faktör değişir: yoğunluk dönüşümü (Ders 2: min-max ve yüzdelik
  germe, sigmoid, log, gamma, histogram eşitleme, CLAHE, histogram eşleme) → filtre (Ders 4: box, ağırlıklı ortalama, Gaussian,
  median, bilateral, Laplacian 4/8-komşu, highboost, unsharp) → segmentasyon → morfoloji → watershed ile ayırma → min. alan →
  (isteğe bağlı, Ders 3) ölçekleme. Baseline'da 4- ve 8-komşuluk da karşılaştırılır. Toplam 64 deney yapılır. Seçim ölçütü geliştirme MAE'sidir.
  Ayrıca TRA işaretçileriyle nesne düzeyinde F1 hesaplanır. F1 < 0.6 olan konfigürasyonlar "geçersiz" sayılır ve seçilmez.
- **Aday pipeline'lar:** A = en iyi zincir, B = A'nın ayırma adımı tersine çevrilmiş hali, C = A'nın segmentasyonu karşı aileden.
- **Nihai pipeline:** doğrulama MAE'si en düşük aday (eşitlikte RMSE, süre, karmaşıklık). Bütün parametreleri `final_pipeline.json` içindedir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `main.ipynb` | Bütün aşamaları çalıştıran notebook |
| `cell_counting.py` | Bütün kod: seçim, ön işleme, segmentasyon, morfoloji, pipeline, metrikler, deneyler, şekiller |
| `selected_frames.csv` | Seçilen kareler, grup, blok, seed, deneme sayısı |
| `experiments.csv` | Bütün kontrollü deneyler: yöntem, parametre, Dev MAE/RMSE/Bias/F1, süre |
| `validation_results.csv` | Baseline + 3 aday pipeline doğrulama sonuçları |
| `final_pipeline.json` | Nihai pipeline ve baseline konfigürasyonu, yazılım sürümleri |
| `test_predictions_locked.csv` | Test referansları okunmadan kaydedilen tahminler |
| `test_results.csv` | Test kareleri: gerçek sayı, tahminler, mutlak hatalar |
| `results/test_summary.csv` | MAE, RMSE, Bias, Exact-count Accuracy, süre |
| `results/fig*.png` | Veri seti görüntüsü içermeyen grafikler (Şekil 1, 5, deney grafiği). GitHub'a girer |
| `results/img_*.png` | Veri seti görüntüsü içeren şekiller (Şekil 2, 3, 4, 6). **Git'e girmez**, yalnızca raporda kullanılır |
