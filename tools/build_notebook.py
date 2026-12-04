"""main.ipynb dosyasını üretir (notebook'u elle düzenlemek yerine bu betik düzenlenebilir).
Kullanım: python tools/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Klasik Görüntü İşleme Yöntemleriyle Mikroskobik Görüntülerde Hücre Segmentasyonu, Sayımı ve Zamansal Analizi

**Veri seti:** Cell Tracking Challenge, Fluo-N2DH-GOWT1 (eğitim arşivi, sekans 01 ve 02)
**Seed:** öğrenci no son 5 hane (29017) + 2026 = **31043**

Bu notebook ödevin bütün aşamalarını sırayla çalıştırır. Asıl kod `cellcount/` paketindedir;
notebook yalnızca adımları çağırır ve sonuçları gösterir. Hücreleri **yukarıdan aşağıya sırayla** çalıştırın.

> ⚠️ **Test sızıntısı kuralı:** Bölüm 12'deki kilit hücresinden sonra GitHub'a commit atmadan
> Bölüm 13'e geçmeyin. Test referans sayıları yalnızca Bölüm 13'te okunur.
""")

md("## 0. Kurulum")
code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Colab: private repo'yu kişisel erişim token'ı ile klonla (token ekranda görünmez)
    from getpass import getpass
    if not os.path.exists("goruntu-isleme-midterm"):
        token = getpass("GitHub token: ")
        subprocess.run(["git", "clone", f"https://{token}@github.com/ozlembid/goruntu-isleme-midterm.git"], check=True)
    os.chdir("goruntu-isleme-midterm")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
sys.path.insert(0, os.getcwd())
print("Çalışma klasörü:", os.getcwd())
""")
code("""
import json
import pandas as pd
from IPython.display import Image, display
from cellcount import config, data, workflow, figures, experiments, pipeline, report_tables
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
config.ensure_dirs()
print("SEED =", config.SEED)
print("Veri klasörü:", config.DATA_ROOT)
""")

md("""
## 1-2. Veri setinin indirilmesi ve ön incelemesi

Arşiv resmî bağlantıdan `data/` klasörüne indirilir ve açılır (yaklaşık birkaç yüz MB).
Ön incelemede görüntü boyutu, veri tipi, yoğunluk aralığı ve histogramlar çıkarılır.
**Not:** Hücre sayısı zaman serisi yalnızca sekans 01 için çizilir; sekans 02 test kaynağı olduğu için
referanslarına bu aşamada bakılmaz.

Rapor için gözlemlenecekler: hücrelerin boyut/parlaklık çeşitliliği, temas eden hücreler,
gürültü, düşük kontrastlı (sönük) hücreler, arka plan düzgünlüğü.
""")
code("""
ddir = data.download_dataset()
stats = figures.dataset_overview(ddir)
display(stats.head(12))
display(Image(str(config.PLOTS_DIR / "fig_dataset_histograms.png")))
display(Image(str(config.PLOTS_DIR / "fig_seq01_reference_counts.png")))
display(Image(str(config.REPORT_FIG_DIR / "fig_dataset_examples.png")))
""")

md("""
## 3. Geliştirme, doğrulama ve test görüntülerinin seçilmesi

`numpy.random.default_rng(31043)` ile tek bir üreteç oluşturulur:
1. Sekans 01'den 5 doğrulama karesi çekilir.
2. Doğrulama karelerine 5 kareden yakın olmayan (fark ≥ 6) kareler arasından 10 geliştirme karesi çekilir.
3. Sekans 02'de 3 başlangıç noktası çekilir; bloklar 5 ardışık karedir ve bloklar arasında en az 5 kare boşluk vardır.
4. Koşul sağlanmazsa **aynı üreteçle** tekrar çekilir (deterministik tekrar). `attempt` sütunu kaçıncı denemede sağlandığını gösterir.

Seçim bir kez yapılır ve `selected_frames.csv`'ye yazılır. Dosya varsa yeniden seçim yapılmaz.
""")
code("""
selected = workflow.step1_select_frames()
display(selected)
from cellcount import selection
print("Kural kontrolü:", selection.check_selection(selected) or "tüm kurallar sağlanıyor ✓")
""")

md("""
## 4. Referans hücre sayıları (yalnızca geliştirme + doğrulama)

`01_GT/TRA/man_trackXXX.tif` içindeki sıfır dışındaki farklı etiketler sayılır.
Test referansları bu aşamada **okunmaz**.
""")
code("""
refs = workflow.step2_references(selected)
display(refs)
""")

md("""
## 5. Baseline: Otsu + bağlı bileşen analizi

Gri seviye görüntü → Otsu eşiği → 8-komşuluk bağlı bileşen etiketleme → sayım.
Sabit minimum alan eşiği geliştirme kümesinde seçilir (Deney E01-E05) ve sonra hiç değiştirilmez.
""")

md("""
## 6-10. Kontrollü deneyler

Aşamalı tasarım: her aşamada yalnızca bir faktör değişir, diğerleri o ana kadarki en iyi ayarda sabit kalır.

| Aşama | Değişen faktör |
|---|---|
| 0 | Baseline min. alan |
| 1 | Yoğunluk dönüşümü (orijinal, contrast stretching, histogram eşitleme, CLAHE ×2, histogram eşleme) |
| 2 | Filtre (yok, Gaussian 3/5/9, median, bilateral, Laplacian keskinleştirme, unsharp) |
| 3 | Segmentasyon (sabit eşik ×2, Otsu, Triangle, Li, adaptif ×4, K-means ×2) |
| 4 | Morfoloji (erosion, dilation, opening 3/7, closing, iki farklı sıra, fill holes, SE 7/11) |
| 5 | Temas eden hücreleri ayırma (yok / distance transform + watershed, 4 farklı min_distance) |
| 6 | Min. alan son ayarı |

**Seçim ölçütü:** geliştirme MAE (eşitlikte RMSE, sonra daha az adım).
**Geçerlilik koşulu:** Sayım hatası, hataların birbirini götürdüğü durumlarda yanıltıcıdır
(ör. 3 fazla + 3 eksik nesne = 0 hata). Bu nedenle her deneyde TRA işaretçileri ile nesne düzeyinde
bir F1 de hesaplanır; F1 < 0.6 olan konfigürasyonlar tabloda kalır ama seçilmez.

Deneyler bittiğinde 3 aday pipeline otomatik oluşturulur:
- **A:** aşamalı deneylerde seçilen en iyi zincir
- **B:** A'nın ayırma adımı tersine çevrilmiş hali (watershed ↔ yalnızca bağlı bileşen)
- **C:** A ile aynı, ama segmentasyon karşı aileden (global eşik ↔ adaptif/K-means) en iyisi
""")
code("""
exp_table, cand = workflow.step3_experiments(selected)
display(exp_table.drop(columns=["Param. (JSON)"]))
""")
code("""
for c in cand["candidates"]:
    print(c["cfg"]["name"], "-", c["note"]); print(json.dumps(c["cfg"], ensure_ascii=False)); print()
print("Baseline:", json.dumps(cand["baseline"], ensure_ascii=False))
print("Histogram eşleme referansı:", cand["match_reference"])
""")

md("""
## 11. Doğrulama ve nihai pipeline seçimi

Baseline ve 3 aday, 5 doğrulama görüntüsünde çalıştırılır. Nihai pipeline: geçerli adaylar arasında en düşük
doğrulama MAE; eşitlikte RMSE, süre ve karmaşıklık. Sonuç `final_pipeline.json` dosyasına yazılır
ve **bundan sonra hiçbir parametre değiştirilmez**.
""")
code("""
val_table = workflow.step4_validate_and_freeze(selected, cand)
display(val_table)
""")
code("""
workflow.figures_dev(selected)
for f in ["fig1_final_pipeline_flowchart.png", "fig_experiments_mae.png"]:
    display(Image(str(config.PLOTS_DIR / f)))
for f in ["fig_baseline_output.png", "fig2_intensity_transforms.png", "fig_filters_crop.png",
          "fig3_segmentation_morphology.png", "fig4_final_pipeline_stages.png"]:
    display(Image(str(config.REPORT_FIG_DIR / f)))
""")

md("""
## 12. Nihai pipeline'ın kilitlenmesi ve test tahminlerinin kaydedilmesi

Bu hücre 15 test görüntüsünde baseline ve nihai pipeline tahminlerini **referansları okumadan** hesaplar ve
`test_predictions_locked.csv` dosyasına yazar. Dosyaya `final_pipeline.json`'un SHA-256 özeti de eklenir;
Bölüm 13 bu özet tutmazsa çalışmaz.

### 🔒 Bu hücreden sonra DUR ve commit at
```bash
jupyter nbconvert --clear-output --inplace main.ipynb   # veri seti görüntülerini notebook'tan temizle
git add final_pipeline.json test_predictions_locked.csv selected_frames.csv experiments.csv \\
        validation_results.csv results/ main.ipynb cellcount/
git commit -m "Kilit: nihai pipeline ve test tahminleri (test referansları okunmadan)"
git push
```
""")
code("""
locked = workflow.step5_predict_test_locked(selected)
display(locked)
""")

md("""
## 13. Bağımsız test performansı

⚠️ Yalnızca kilit commit'i GitHub'a gönderildikten sonra çalıştırın.
Metrikler: MAE, RMSE, Bias (ortalama işaretli hata; + fazla sayım, − eksik sayım),
Exact-count Accuracy (tam doğru sayılan kare oranı) ve ortalama işlem süresi.
""")
code("""
test_results, test_summary = workflow.step6_evaluate_test()
display(test_results); display(test_summary)
""")

md("""
## 14. Ardışık görüntülerde zamansal analiz

Her test bloğu için kare numarasına karşı gerçek sayı, baseline ve nihai pipeline aynı grafikte gösterilir.
Raporda: ardışık karelerde gerçek sayı neredeyse sabitken tahminin sıçraması, segmentasyonun kararsızlığını
(ör. birleşen/ayrılan hücreler, eşik değişimi) gösterir. Mitoz (bölünme) veya görüş alanına giren/çıkan
hücreler gerçek sayıyı da değiştirir.
""")
code("""
workflow.figures_test()
display(Image(str(config.PLOTS_DIR / "fig5_temporal_counts.png")))
display(Image(str(config.REPORT_FIG_DIR / "fig6_success_failure_examples.png")))
""")

md("## Rapor tabloları (Tablo 1-5)")
code("""
from IPython.display import Markdown
display(Markdown(report_tables.build()))
""")

md("""
---
**GitHub'a göndermeden önce:** `jupyter nbconvert --clear-output --inplace main.ipynb` ile çıktıları temizleyin
(ödev Bölüm 18.5: veri seti görüntüleri GitHub'a yüklenmez). `data/` ve `report_figures/` klasörleri `.gitignore` ile dışarıda tutulur.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "main.ipynb"
nbf.write(nb, out)
print("yazıldı:", out)
