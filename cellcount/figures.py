"""Rapor şekilleri.

Veri seti görüntüsü İÇEREN şekiller  -> report_figures/  (GitHub'a yüklenmez, .gitignore)
Yalnızca sayı/grafik içeren şekiller -> results/plots/   (GitHub'a yüklenebilir)
"""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from skimage import measure, segmentation  # noqa: E402

from . import config, data, pipeline, preprocess, segment, morph  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"kaydedildi: {path.relative_to(config.PROJECT_ROOT)}")


def _overlay(ax, img8, labels, markers=None, title=""):
    rgb = segmentation.mark_boundaries(np.dstack([img8] * 3) / 255.0, labels, color=(1, 0.2, 0.2), mode="outer")
    ax.imshow(rgb)
    if markers is not None:
        props = measure.regionprops(markers)
        if props:
            ys, xs = zip(*[p.centroid for p in props])
            ax.plot(xs, ys, "c+", ms=5, mew=1)
    ax.set_title(title)
    ax.axis("off")


# ------------------------------------------------------------------ Bölüm 2
def dataset_overview(ddir=None, n_sample=10):
    """Görüntü boyutu, veri tipi, yoğunluk istatistikleri, histogram.
    Hücre sayısı istatistikleri yalnızca sekans 01 için hesaplanır (sekans 02
    test kaynağıdır; referanslarına önceden bakmamak için)."""
    ddir = ddir or data.dataset_dir()
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, seq in enumerate(("01", "02")):
        frames = data.list_frames(ddir, seq)
        sample = frames[:: max(1, len(frames) // n_sample)]
        vals = []
        for f in sample:
            im = data.load_frame(ddir, seq, f)
            vals.append(im.ravel())
            rows.append({"sequence": seq, "frame": f, "shape": "x".join(map(str, im.shape)),
                         "dtype": str(im.dtype), "min": int(im.min()), "max": int(im.max()),
                         "mean": round(float(im.mean()), 2), "std": round(float(im.std()), 2),
                         "p1": float(np.percentile(im, 1)), "p99": float(np.percentile(im, 99))})
        v = np.concatenate(vals)
        axes[k].hist(v, bins=256, color="0.3", log=True)
        axes[k].set_title(f"Sekans {seq}: {len(frames)} kare, örnek {len(sample)} kare histogramı (log)")
        axes[k].set_xlabel("piksel yoğunluğu")
    _save(fig, config.PLOTS_DIR / "fig_dataset_histograms.png")
    stats = pd.DataFrame(rows)
    stats.to_csv(config.RESULTS_DIR / "dataset_overview.csv", index=False)

    # Sekans 01 hücre sayısı zaman serisi + nesne alanı dağılımı (TRA işaretçileri)
    f01 = data.list_frames(ddir, "01")
    counts = [data.reference_count(ddir, "01", f) for f in f01]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(f01, counts, "-o", ms=2)
    ax.set_xlabel("kare")
    ax.set_ylabel("referans hücre sayısı")
    ax.set_title("Sekans 01 referans hücre sayısı (TRA)")
    _save(fig, config.PLOTS_DIR / "fig_seq01_reference_counts.png")

    # Örnek görüntüler (veri seti görüntüsü -> report_figures)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for k, seq in enumerate(("01", "02")):
        im8 = preprocess.to_uint8(data.load_frame(ddir, seq, data.list_frames(ddir, seq)[0]))
        axes[k].imshow(im8, cmap="gray")
        axes[k].set_title(f"Sekans {seq}, ilk kare (uint8'e ölçekli)")
        axes[k].axis("off")
    _save(fig, config.REPORT_FIG_DIR / "fig_dataset_examples.png")
    print(stats.groupby("sequence")[["min", "max", "mean", "std"]].agg(["min", "max"]).round(1).to_string())
    return stats


# ------------------------------------------------------------------ Şekil 1
def fig1_flowchart(final_cfg: dict, path=None):
    c = pipeline.normalize_cfg(final_cfg)
    steps = [("Girdi", "Ham floresan görüntü\n(TIFF) -> uint8"),
             ("Yoğunluk", pipeline.describe_intensity(c)),
             ("Filtre", pipeline.describe_filters(c)),
             ("Segmentasyon", pipeline.describe_segmentation(c)),
             ("Morfoloji", " > ".join(o["op"] + str(o.get("size", "")) for o in c["morphology"]) or "yok")]
    sep = c["separation"]
    steps.append(("Ayırma", f"distance transform +\nwatershed (min_dist={sep.get('min_distance')})"
                  if sep.get("method") == "watershed" else "bağlı bileşen\netiketleme (8-komşu)"))
    steps.append(("Eleme", f"alan < {c.get('min_area', 0)} px\nnesneleri at"))
    steps.append(("Çıktı", "hücre sayısı\n+ etiket görüntüsü"))
    fig, ax = plt.subplots(figsize=(3.6, 0.95 * len(steps)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for i, (h, t) in enumerate(steps):
        y = len(steps) - i - 0.85
        ax.add_patch(FancyBboxPatch((0.05, y), 0.9, 0.7, boxstyle="round,pad=0.02",
                                    fc="#e8eef7" if 0 < i < len(steps) - 1 else "#d9ead3", ec="0.3"))
        ax.text(0.5, y + 0.35, f"{h}\n{t}", ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            ax.annotate("", (0.5, y - 0.13), (0.5, y), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_title(f"Şekil 1. Nihai pipeline ({final_cfg.get('name', '')})")
    _save(fig, path or config.PLOTS_DIR / "fig1_final_pipeline_flowchart.png")


# ------------------------------------------------------------------ Şekil 2
def fig2_intensity(raw, ctx, title_suffix=""):
    img = preprocess.to_uint8(raw)
    variants = [("Orijinal (dönüşüm yok)", img),
                ("Contrast stretching (1-99.5%)", preprocess.contrast_stretch(img)),
                ("Histogram equalization", preprocess.hist_equalize(img)),
                ("CLAHE (clip=2, tile=8)", preprocess.clahe(img, 2, 8))]
    if ctx.get("match_reference") is not None:
        variants.append(("Histogram matching (dev ref.)", preprocess.hist_match(img, ctx["match_reference"])))
    n = len(variants)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6), gridspec_kw={"height_ratios": [3, 1.3]})
    for k, (t, im) in enumerate(variants):
        axes[0, k].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, k].set_title(t, fontsize=8)
        axes[0, k].axis("off")
        axes[1, k].hist(im.ravel(), bins=256, range=(0, 255), color="0.3", log=True)
        axes[1, k].set_xlim(0, 255)
        axes[1, k].set_yticks([])
    fig.suptitle("Şekil 2. Yoğunluk dönüşümleri ve histogramları (log ölçek) " + title_suffix)
    _save(fig, config.REPORT_FIG_DIR / "fig2_intensity_transforms.png")


def fig_filters(raw, cfg, ctx, crop=None):
    """Filtrelerin bir kesit üzerinde karşılaştırması (yakınlaştırılmış)."""
    c = pipeline.normalize_cfg(cfg)
    img = preprocess.apply_intensity(preprocess.to_uint8(raw), c["intensity"], ctx)
    h, w = img.shape
    crop = crop or (slice(h // 3, h // 3 + 256), slice(w // 3, w // 3 + 256))
    variants = [("Filtre yok", img), ("Gaussian 3x3", preprocess.gaussian(img, 3)),
                ("Gaussian 5x5", preprocess.gaussian(img, 5)), ("Gaussian 9x9", preprocess.gaussian(img, 9)),
                ("Median 5x5", preprocess.median(img, 5)), ("Laplacian keskinleştirme", preprocess.sharpen_laplacian(img))]
    fig, axes = plt.subplots(1, len(variants), figsize=(2.6 * len(variants), 3))
    for ax, (t, im) in zip(axes, variants):
        ax.imshow(im[crop], cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.suptitle("Filtrelerin aynı kesit üzerindeki etkisi")
    _save(fig, config.REPORT_FIG_DIR / "fig_filters_crop.png")


# ------------------------------------------------------------------ Şekil 3
def fig3_seg_morph(raw, cfg, ctx, ref_markers=None, ref_count=None, fixed_T=None):
    c = pipeline.normalize_cfg(cfg)
    st = pipeline.run_pipeline(raw, c, ctx, keep_stages=True)["stages"]
    pre = st["2_filter"]
    T = fixed_T if fixed_T is not None else int(cv2.threshold(pre, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    segs = [("Sabit eşik T=%d" % T, segment.fixed_threshold(pre, T)), ("Otsu", segment.otsu(pre)),
            ("Adaptif (b=151, C=-15)", segment.adaptive(pre, 151, -15)), ("K-means (k=2)", segment.kmeans(pre, 2)),
            ("Triangle", segment.triangle(pre)), ("Li", segment.li(pre))]
    base_mask = segment.apply_segmentation(pre, c["segmentation"])
    morphs = [("Morfoloji yok", []), ("Opening 3", [{"op": "open", "size": 3}]),
              ("Opening 11", [{"op": "open", "size": 11}]),
              ("Open 7 > Close 7", [{"op": "open", "size": 7}, {"op": "close", "size": 7}]),
              ("Close 7 > Open 7", [{"op": "close", "size": 7}, {"op": "open", "size": 7}])]
    ncol = max(len(segs), len(morphs) + 1)
    fig, axes = plt.subplots(2, ncol, figsize=(2.9 * ncol, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    ma = c.get("min_area", 0)
    for k, (t, m) in enumerate(segs):
        n = len(np.unique(morph.filter_labels_by_area(morph.label_components(m), ma))) - 1
        axes[0, k].imshow(m, cmap="gray")
        axes[0, k].set_title(f"{t}\nsayım={n}", fontsize=8)
    for k, (t, ops) in enumerate(morphs):
        m = morph.apply_morphology(base_mask, ops)
        lab = morph.filter_labels_by_area(morph.label_components(m), ma)
        axes[1, k].imshow(m, cmap="gray")
        axes[1, k].set_title(f"{c['segmentation']['method']} + {t}\nsayım={len(np.unique(lab)) - 1}", fontsize=8)
    m = morph.apply_morphology(base_mask, c["morphology"])
    lab = morph.filter_labels_by_area(morph.watershed_split(m, 15, 2.0), ma)
    _overlay(axes[1, len(morphs)], st["0_original"], lab, ref_markers,
             f"+ watershed (md=15)\nsayım={len(np.unique(lab)) - 1}")
    sup = "Şekil 3. Segmentasyon (üst) ve morfolojik işlem (alt) çıktıları"
    if ref_count is not None:
        sup += f" — referans sayı = {ref_count}"
    fig.suptitle(sup)
    _save(fig, config.REPORT_FIG_DIR / "fig3_segmentation_morphology.png")


# ------------------------------------------------------------------ Şekil 4
def fig4_stages(raw, cfg, ctx, ref_markers=None, ref_count=None, fname="fig4_final_pipeline_stages.png"):
    out = pipeline.run_pipeline(raw, cfg, ctx, keep_stages=True)
    st = out["stages"]
    c = pipeline.normalize_cfg(cfg)
    panels = [("1. Orijinal (uint8)", st["0_original"], "gray"),
              (f"2. Yoğunluk: {pipeline.describe_intensity(c)}", st["1_intensity"], "gray"),
              (f"3. Filtre: {pipeline.describe_filters(c)}", st["2_filter"], "gray"),
              (f"4. Segmentasyon: {pipeline.describe_segmentation(c)}", st["3_segmentation"], "gray"),
              (f"5. Morfoloji: {pipeline.describe_morphology(c).split('|')[0]}", st["4_morphology"], "gray")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for ax, (t, im, cm) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    title = f"6. Etiketler (sayım={out['count']}"
    title += f", referans={ref_count})" if ref_count is not None else ")"
    _overlay(axes[1, 2], st["0_original"], st["5_labels"], ref_markers, title)
    head = "Şekil 4. Nihai pipeline aşamaları" if cfg.get("name") != "Baseline" else "Baseline (Otsu + bağlı bileşen) çıktısı"
    fig.suptitle(f"{head} ({cfg.get('name', '')}); kırmızı: tespit sınırı, camgöbeği +: referans işaretçi")
    _save(fig, config.REPORT_FIG_DIR / fname)


# ------------------------------------------------------------------ Deney grafiği
def fig_experiments(exp_csv=None):
    df = pd.read_csv(exp_csv or config.EXPERIMENTS_CSV)
    stages = list(dict.fromkeys(df["Aşama"]))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(stages.index(s)) for s in df["Aşama"]]
    fig, ax = plt.subplots(figsize=(max(8, 0.32 * len(df)), 3.6))
    ax.bar(df["Deney ID"], df["Dev MAE"], color=colors)
    for i, sel in enumerate(df["Seçildi"].fillna("")):
        if sel:
            ax.text(i, df["Dev MAE"].iloc[i], "★", ha="center", va="bottom")
    ax.set_ylabel("Geliştirme MAE")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Deney ID"], rotation=90)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(stages))]
    ax.legend(handles, stages, fontsize=7, ncol=4, loc="upper right")
    ax.set_title("Kontrollü deneylerin geliştirme MAE değerleri (★ = aşamada seçilen)")
    _save(fig, config.PLOTS_DIR / "fig_experiments_mae.png")


# ------------------------------------------------------------------ Şekil 5
def fig5_temporal(test_results=None):
    df = pd.read_csv(test_results or config.TEST_RESULTS_CSV)
    blocks = sorted(df.block.unique())
    fig, axes = plt.subplots(1, len(blocks), figsize=(4.2 * len(blocks), 3.3), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), blocks):
        d = df[df.block == b].sort_values("frame")
        ax.plot(d.frame, d.true_count, "k-o", label="Gerçek (TRA)")
        ax.plot(d.frame, d.baseline_pred, "s--", color="#d95f02", label="Baseline")
        ax.plot(d.frame, d.final_pred, "^-", color="#1b9e77", label="Nihai pipeline")
        ax.set_title(f"Test bloğu {b}: kare {d.frame.min()}–{d.frame.max()}")
        ax.set_xlabel("kare numarası")
        ax.set_xticks(d.frame)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("hücre sayısı")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Şekil 5. Test bloklarında gerçek ve tahmin edilen hücre sayısının zamansal değişimi", y=1.04)
    _save(fig, config.PLOTS_DIR / "fig5_temporal_counts.png")


# ------------------------------------------------------------------ Şekil 6
def fig6_examples(final: dict, ctx: dict, test_results=None):
    """Başarılı (en küçük hata), hatalı (en büyük hata) ve zorlayıcı (baseline'ın en çok
    yanıldığı) test kareleri; baseline ve nihai pipeline yan yana."""
    ddir = data.dataset_dir()
    df = pd.read_csv(test_results or config.TEST_RESULTS_CSV, dtype={"sequence": str})
    df["sequence"] = df.sequence.str.zfill(2)
    picks = [("Başarılı", df.sort_values(["final_abs_err", "frame"]).iloc[0]),
             ("Hatalı", df.sort_values(["final_abs_err", "frame"], ascending=[False, True]).iloc[0]),
             ("Zorlayıcı (baseline'ın en kötüsü)", df.sort_values(["baseline_abs_err", "frame"], ascending=[False, True]).iloc[0])]
    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 4.4 * len(picks)))
    for i, (kind, r) in enumerate(picks):
        raw = data.load_frame(ddir, r.sequence, int(r.frame))
        mk = data.reference_labels(ddir, r.sequence, int(r.frame))
        for j, (nm, cfg) in enumerate((("Baseline", final["baseline"]), ("Nihai", final["final_pipeline"]))):
            out = pipeline.run_pipeline(raw, cfg, ctx, keep_stages=True)
            _overlay(axes[i, j], out["stages"]["0_original"], out["labels"], mk,
                     f"{kind} — kare {int(r.frame)} ({r.block})\n{nm}: tahmin={out['count']}, gerçek={int(r.true_count)}")
    fig.suptitle("Şekil 6. Başarılı, hatalı ve zorlayıcı sayım örnekleri (camgöbeği +: referans hücre)")
    _save(fig, config.REPORT_FIG_DIR / "fig6_success_failure_examples.png")
