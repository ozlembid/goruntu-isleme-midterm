# Rapor şablonu (6–8 sayfa, ödev Bölüm 16)

Köşeli parantezli yerler (`[...]`) kodu gerçek veriyle çalıştırdıktan sonra doldurulacak.
Tablolar `results/report_tables.md` dosyasında hazır üretilir. Şekiller `results/plots/` ve `report_figures/` klasörlerindedir.
Her tablo ve şekil metinde numarasıyla anılmalı ve yorumlanmalıdır.

---

## 1. Giriş ve Problem Tanımı (~0.5 sayfa)
- Floresan mikroskopide hücre sayımı neden önemli (proliferasyon, ilaç yanıtı, zaman atlamalı deneyler).
- Klasik yöntemlerin güçlükleri: sönük hücreler, temas eden hücreler, gürültü (bkz. `docs/OGRENME_NOTLARI.md` §1).
- Amaç: farklı yöntemleri **kontrollü deneylerle** karşılaştırmak ve en uygun pipeline'ı doğrulama verisiyle seçmek.
- Kapsam: yalnızca klasik yöntemler, sayım düzeyinde değerlendirme. Piksel maskesi ve bireysel hücre takibi kapsam dışı.

## 2. Veri Seti ve Deneysel Tasarım (~1 sayfa)
- Fluo-N2DH-GOWT1: [kare sayısı], [çözünürlük], [veri tipi], [yoğunluk aralığı] (`results/dataset_overview.csv`).
  Histogram gözlemi: [arka plan baskın, tek tepe + uzun kuyruk mu?].
- Gözlenen güçlükler: [Şekil: fig_dataset_examples üzerinden temas eden / sönük hücre örnekleri].
- Seed = 31043, seçim algoritması (tek üreteç, deterministik tekrar, ≥ 5 kare boşluk).
- **Tablo 1** (seçilen kareler).
- Referans sayılar: TRA etiketlerindeki farklı pozitif kimlikler. Geliştirme referans aralığı: [min–max].
- Kümelerin kullanım amacı (geliştirme: deney, doğrulama: seçim, test: yalnızca son değerlendirme).

## 3. Yöntem ve Pipeline Tasarımı (~1.5 sayfa)
- Baseline: Otsu + 8-komşu CCL + min_area=[...] (E01–E05 ile seçildi).
- Yöntem havuzu: yoğunluk (5), filtre (7), segmentasyon (6 yöntem ailesi), morfoloji (4 işlem, 2+ SE boyutu, 2 sıra), watershed.
- Aşamalı kontrollü deney tasarımı ve F1 geçerlilik koşulunun gerekçesi.
- Üç aday pipeline (A, B, C) ve nasıl oluşturuldukları.
- **Şekil 1**: nihai pipeline akış diyagramı.

## 4. Deneysel Karşılaştırmalar ve Parametre Analizi (~2 sayfa)
- **Tablo 2** (bütün deneyler; çok uzunsa ana metne temsilî satırlar, tamamı Ek'e).
- Deney grafiği (`fig_experiments_mae.png`).
- **Şekil 2**: yoğunluk dönüşümleri + histogramlar. Yorum: [hangisi MAE'yi düşürdü/yükseltti, neden].
- Filtre karşılaştırması (`fig_filters_crop.png`). Gaussian 3→5→9 ile MAE değişimi: [E..].
- **Şekil 3**: segmentasyon ve morfoloji çıktıları. Yorum: [adaptif eşiğin düz arka plandaki davranışı, open/close sırası].
- Watershed min_distance analizi: [E..–E..], aşırı ve yetersiz bölütleme dengesi.
- **Şekil 4**: nihai pipeline aşama aşama.

## 5. Doğrulama ve Nihai Yöntemin Belirlenmesi (~0.5 sayfa)
- **Tablo 3**. Seçim gerekçesi sayılarla: "[X] doğrulama MAE'si [..] ile en düşük; RMSE [..]; süre [..]".
- Nihai parametrelerin tamamı (`final_pipeline.json`).
- Geliştirme ile doğrulama MAE'si karşılaştırması (aşırı uyum var mı?).

## 6. Bağımsız Test Sonuçları (~1.5 sayfa)
- **Tablo 4** (15 kare) ve **Tablo 5** (özet).
- Baseline'a göre iyileşme: MAE [..] → [..], Bias [..] → [..].
- Doğrulama ve test karşılaştırması: [test MAE doğrulamadan büyük/küçük; sebebi farklı sekans].
- **Şekil 5**: zamansal grafikler. Her blok için ayrı yorum, ani sıçramaların nedenleri.
- **Şekil 6**: başarılı / hatalı / zorlayıcı örnekler ve hata türleri (bkz. öğrenme notları §11).

## 7. Tartışma ve Sonuç (~1 sayfa)
Bölüm 15'teki 9 soruya sırayla, sayılara dayanarak cevap ver:
1. Hangi yoğunluk dönüşümü daha başarılı? 2. Filtre ve kernel boyutunun etkisi? 3. Hangi segmentasyon?
4. Morfoloji sırası ve SE boyutunun etkisi? 5. Hangi işlemler ölçülebilir iyileşme sağladı?
6. Doğrulamada başarılı olan testte de başarılı mı? 7. Nihai pipeline baseline'dan iyi mi?
8. Hatalı sayımların ana nedenleri? 9. Başka mikroskobik görüntülere uygulanırken sınırlamalar
   (farklı hücre boyutu → min_area/min_distance, farklı modalite (faz kontrastı), yoğun popülasyon)?
- Geliştirilebilecek yönler: hücre boyutuna göre otomatik min_distance, h-maxima işaretçiler, zamansal tutarlılık (komşu karelerden bilgi).

## 8. Kaynakça
- Maška, M. et al. (2014). A benchmark for comparison of cell tracking algorithms. *Bioinformatics*, 30(11), 1609–1617.
- Ulman, V. et al. (2017). An objective comparison of cell-tracking algorithms. *Nature Methods*, 14, 1141–1152.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1), 62–66.
- Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, 474–485.
- Zack, G. W., Rogers, W. E., Latt, S. A. (1977). Automatic measurement of sister chromatid exchange frequency (Triangle). *J. Histochem. Cytochem.*, 25(7), 741–753.
- Li, C. H., Lee, C. K. (1993). Minimum cross entropy thresholding. *Pattern Recognition*, 26(4), 617–625.
- Beucher, S., Meyer, F. (1993). The morphological approach to segmentation: the watershed transformation. In *Mathematical Morphology in Image Processing*, 433–481.
- Gonzalez, R. C., Woods, R. E. *Digital Image Processing*, 4th ed., Pearson, 2018.
- Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal*. / van der Walt, S. et al. (2014). scikit-image. *PeerJ*, 2, e453.
