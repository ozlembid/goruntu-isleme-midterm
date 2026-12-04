"""Kontrollü deneyler (Bölüm 6-10) ve aday pipeline üretimi.

Yöntem: AŞAMALI (ileri yönlü) kontrollü deney tasarımı.
Her aşamada YALNIZCA bir faktör değiştirilir; diğer bütün adımlar o ana kadarki
en iyi konfigürasyonda sabit tutulur. Aşamanın en iyi seçeneği bir sonraki aşamaya
taşınır. "En iyi" = geçerli olanlar (nesne-işaretçi F1 >= MIN_VALID_F1) arasında
geliştirme MAE'si en düşük; eşitlikte RMSE, sonra daha basit olan.

  Aşama 0  Baseline min. alan eşiği     (Otsu + bağlı bileşen, yalnızca min_area değişir)
  Aşama 1  Yoğunluk dönüşümü            (orijinal / germe / hist. eşitleme / CLAHE / eşleme)
  Aşama 2  Yumuşatma-keskinleştirme      (yok / Gauss 3,5,9 / median / bilateral / keskinleştirme)
  Aşama 3  Segmentasyon                  (sabit / Otsu / üçgen / Li / adaptif / K-means)
  Aşama 4  Morfoloji (işlem, SE boyutu, sıra)
  Aşama 5  Temas eden hücreleri ayırma   (yok / watershed farklı min_distance)
  Aşama 6  Minimum nesne alanı (son ayar)

Geliştirme kümesinde seçilen ayarlar doğrulama kümesinde sınanır; test kümesi
bu modülde HİÇ kullanılmaz.
"""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd

from . import data, metrics, pipeline, preprocess

GLOBAL_SEG = {"fixed", "otsu", "triangle", "li"}


# --------------------------------------------------------------------------
# Veri yükleme
# --------------------------------------------------------------------------
def load_group(ddir, selected: pd.DataFrame, group: str, with_reference: bool = True) -> list[dict]:
    """Bir veri grubunun görüntülerini (ve istenirse referans sayılarını) belleğe alır.
    TEST grubu için with_reference=False kullanılmalıdır (sızıntı önleme)."""
    rows = selected[selected.group == group].sort_values("frame")
    items = []
    for r in rows.itertuples():
        seq = str(r.sequence).zfill(2)
        it = {"sequence": seq, "frame": int(r.frame), "block": r.block,
              "image": data.load_frame(ddir, seq, int(r.frame))}
        if with_reference:
            it["ref"] = data.reference_count(ddir, seq, int(r.frame))
            it["markers"] = data.reference_labels(ddir, seq, int(r.frame))
        items.append(it)
    return items


def choose_match_reference(dev_items: list[dict]) -> dict:
    """Histogram eşleme referansı: geliştirme kümesinde ortalama parlaklığı medyan olan kare.
    (Ödev: referans görüntü yalnızca geliştirme kümesinden seçilmeli.)"""
    means = [preprocess.to_uint8(it["image"]).mean() for it in dev_items]
    idx = int(np.argsort(means)[len(means) // 2])
    it = dev_items[idx]
    return {"sequence": it["sequence"], "frame": it["frame"]}


def make_ctx(ddir, match_ref: dict | None) -> dict:
    if not match_ref:
        return {}
    raw = data.load_frame(ddir, match_ref["sequence"], match_ref["frame"])
    return {"match_reference": preprocess.to_uint8(raw)}


# --------------------------------------------------------------------------
# Değerlendirme
# --------------------------------------------------------------------------
def evaluate(cfg: dict, items: list[dict], ctx: dict) -> dict:
    preds, times, f1s = [], [], []
    for it in items:
        t0 = time.perf_counter()
        out = pipeline.run_pipeline(it["image"], cfg, ctx)
        times.append(time.perf_counter() - t0)
        preds.append(out["count"])
        if it.get("markers") is not None:
            f1s.append(metrics.marker_match(out["labels"], it["markers"])["F1"])
    refs = [it["ref"] for it in items]
    m = metrics.count_metrics(preds, refs)
    m["mean_time_s"] = float(np.mean(times))
    m["F1"] = float(np.mean(f1s)) if f1s else float("nan")
    m["preds"] = preds
    m["refs"] = refs
    return m


# Geçerlilik koşulu: sayımı "tesadüfen" doğru olan anlamsız segmentasyonları elemek için
# nesne-işaretçi eşleşme F1'i bu değerin altındaki konfigürasyonlar seçilmez
# (ama tabloya yine yazılır ve tartışılır).
MIN_VALID_F1 = 0.6


def _key(r: dict):
    invalid = not (r.get("F1", 1.0) >= MIN_VALID_F1)
    return (invalid, round(r["MAE"], 6), round(r["RMSE"], 6), pipeline.complexity(r["cfg"]))


def _better(a: dict, b: dict) -> bool:
    """a, b'den daha iyi mi? Önce geçerlilik (F1 >= MIN_VALID_F1), sonra MAE,
    eşitlikte RMSE, sonra karmaşıklık (daha az adım)."""
    return _key(a) < _key(b)


class ExperimentRunner:
    def __init__(self, dev_items, ctx, verbose=True):
        self.items = dev_items
        self.ctx = ctx
        self.rows = []
        self.per_image = []
        self.results = {}  # exp_id -> dict(cfg, metrics)
        self.verbose = verbose

    def run(self, stage: str, factor: str, cfg: dict) -> dict:
        exp_id = f"E{len(self.rows) + 1:02d}"
        cfg = pipeline.normalize_cfg(cfg)
        cfg["name"] = exp_id
        m = evaluate(cfg, self.items, self.ctx)
        res = {"id": exp_id, "stage": stage, "factor": factor, "cfg": cfg, **m}
        self.results[exp_id] = res
        self.rows.append({
            "Deney ID": exp_id,
            "Aşama": stage,
            "Değişen faktör": factor,
            "Yoğunluk": pipeline.describe_intensity(cfg),
            "Filtre": pipeline.describe_filters(cfg),
            "Segment.": pipeline.describe_segmentation(cfg),
            "Morfoloji": pipeline.describe_morphology(cfg),
            "min_area": cfg.get("min_area", 0),
            "Dev MAE": round(m["MAE"], 3),
            "Dev RMSE": round(m["RMSE"], 3),
            "Dev Bias": round(m["Bias"], 3),
            "Dev F1 (işaretçi)": round(m["F1"], 3),
            "Ort. süre (s)": round(m["mean_time_s"], 4),
            "Seçildi": "",
            "Param. (JSON)": json.dumps({k: v for k, v in cfg.items() if k != "name"}, ensure_ascii=False),
        })
        for it, p in zip(self.items, m["preds"]):
            self.per_image.append({"Deney ID": exp_id, "frame": it["frame"], "ref": it["ref"], "pred": p})
        if self.verbose:
            print(f"{exp_id} [{stage}] {factor:<38s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} "
                  f"Bias={m['Bias']:+.2f} F1={m['F1']:.2f} t={m['mean_time_s']:.3f}s")
        return res

    def stage(self, stage: str, variants: list[tuple[str, dict]]) -> dict:
        """Bir aşamadaki tüm varyantları çalıştırır, en iyisini işaretleyip döndürür."""
        best = None
        for factor, cfg in variants:
            r = self.run(stage, factor, cfg)
            if best is None or _better(r, best):
                best = r
        for row in self.rows:
            if row["Deney ID"] == best["id"]:
                row["Seçildi"] = "✓"
        if self.verbose:
            print(f"  -> {stage} için seçilen: {best['id']} ({best['factor']})\n")
        return best

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def _with(cfg: dict, **changes) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in changes.items():
        c[k] = copy.deepcopy(v)
    return c


def run_all_experiments(dev_items, ctx, verbose=True):
    """Bütün aşamaları çalıştırır. (runner, baseline_cfg, aday_pipeline_listesi) döndürür."""
    R = ExperimentRunner(dev_items, ctx, verbose)
    base = pipeline.normalize_cfg(pipeline.BASELINE_TEMPLATE)

    # Aşama 0: Baseline (Otsu + CCL) için sabit minimum alan eşiği
    s0 = R.stage("0-Baseline min_area",
                 [(f"min_area={a}", _with(base, min_area=a)) for a in (0, 50, 100, 200, 400)])
    baseline_cfg = _with(s0["cfg"], name="Baseline")
    cur = s0["cfg"]

    # Aşama 1: Yoğunluk dönüşümleri (orijinal mutlaka dahil)
    s1 = R.stage("1-Yoğunluk", [
        ("orijinal (dönüşüm yok)", _with(cur, intensity={"method": "none"})),
        ("contrast stretching 1-99.5%", _with(cur, intensity={"method": "stretch", "p_low": 1, "p_high": 99.5})),
        ("histogram equalization", _with(cur, intensity={"method": "histeq"})),
        ("CLAHE clip=2 tile=8", _with(cur, intensity={"method": "clahe", "clip": 2.0, "tile": 8})),
        ("CLAHE clip=4 tile=8", _with(cur, intensity={"method": "clahe", "clip": 4.0, "tile": 8})),
        ("histogram matching (dev ref.)", _with(cur, intensity={"method": "match"})),
    ])
    cur = s1["cfg"]

    # Aşama 2: Filtreler (filtresiz mutlaka dahil, Gauss iki farklı kernel)
    s2 = R.stage("2-Filtre", [
        ("filtre yok", _with(cur, filters=[])),
        ("Gaussian 3x3", _with(cur, filters=[{"method": "gaussian", "ksize": 3}])),
        ("Gaussian 5x5", _with(cur, filters=[{"method": "gaussian", "ksize": 5}])),
        ("Gaussian 9x9", _with(cur, filters=[{"method": "gaussian", "ksize": 9}])),
        ("Median 5x5", _with(cur, filters=[{"method": "median", "ksize": 5}])),
        ("Bilateral d=9", _with(cur, filters=[{"method": "bilateral", "d": 9, "sigma_color": 50, "sigma_space": 9}])),
        ("Laplacian keskinleştirme", _with(cur, filters=[{"method": "laplacian_sharpen"}])),
        ("Gaussian 5x5 + unsharp", _with(cur, filters=[{"method": "gaussian", "ksize": 5},
                                                       {"method": "unsharp", "ksize": 9, "amount": 1.0}])),
    ])
    cur = s2["cfg"]

    # Aşama 3: Segmentasyon. Sabit eşik değeri, geliştirme görüntülerinin
    # (mevcut ön işlemeden sonraki) Otsu eşiklerinin ortalamasından türetilir.
    import cv2
    ots = []
    for it in dev_items:
        r = pipeline.run_pipeline(it["image"], cur, ctx, keep_stages=True)["stages"]["2_filter"]
        ots.append(cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    T = int(round(float(np.mean(ots))))
    seg_variants = [
        (f"sabit eşik T={T} (dev Otsu ort.)", {"method": "fixed", "T": T}),
        (f"sabit eşik T={max(T - 10, 1)}", {"method": "fixed", "T": max(T - 10, 1)}),
        ("Otsu", {"method": "otsu"}),
        ("Triangle", {"method": "triangle"}),
        ("Li", {"method": "li"}),
        ("Adaptif Gauss b=151 C=-5", {"method": "adaptive", "block": 151, "C": -5}),
        ("Adaptif Gauss b=151 C=-15", {"method": "adaptive", "block": 151, "C": -15}),
        ("Adaptif Gauss b=301 C=-15", {"method": "adaptive", "block": 301, "C": -15}),
        ("Adaptif b=151 C=-5 ∧ >0.5·Otsu", {"method": "adaptive", "block": 151, "C": -5, "global_floor": 0.5}),
        ("K-means k=2", {"method": "kmeans", "k": 2}),
        ("K-means k=3", {"method": "kmeans", "k": 3}),
    ]
    seg_results = []
    best3 = None
    for factor, seg in seg_variants:
        r = R.run("3-Segmentasyon", factor, _with(cur, segmentation=seg))
        seg_results.append(r)
        if best3 is None or _better(r, best3):
            best3 = r
    for row in R.rows:
        if row["Deney ID"] == best3["id"]:
            row["Seçildi"] = "✓"
    if verbose:
        print(f"  -> 3-Segmentasyon için seçilen: {best3['id']} ({best3['factor']})\n")
    cur = best3["cfg"]

    # Aşama 4: Morfoloji (4 temel işlem, iki SE boyutu, iki farklı sıra)
    s4 = R.stage("4-Morfoloji", [
        ("morfoloji yok", _with(cur, morphology=[])),
        ("erosion 5", _with(cur, morphology=[{"op": "erode", "size": 5}])),
        ("dilation 5", _with(cur, morphology=[{"op": "dilate", "size": 5}])),
        ("opening 3", _with(cur, morphology=[{"op": "open", "size": 3}])),
        ("opening 7", _with(cur, morphology=[{"op": "open", "size": 7}])),
        ("closing 7", _with(cur, morphology=[{"op": "close", "size": 7}])),
        ("opening 7 > closing 7", _with(cur, morphology=[{"op": "open", "size": 7}, {"op": "close", "size": 7}])),
        ("closing 7 > opening 7", _with(cur, morphology=[{"op": "close", "size": 7}, {"op": "open", "size": 7}])),
        ("opening 7 > fill holes", _with(cur, morphology=[{"op": "open", "size": 7}, {"op": "fill_holes"}])),
        ("opening 11 > fill holes", _with(cur, morphology=[{"op": "open", "size": 11}, {"op": "fill_holes"}])),
    ])
    cur = s4["cfg"]

    # Aşama 5: Temas eden hücrelerin ayrılması
    ws_results = []
    s5_best = None
    variants5 = [("ayırma yok (CCL)", _with(cur, separation={"method": "none"}))]
    for md in (7, 11, 15, 21):
        variants5.append((f"watershed min_dist={md} σ=2",
                          _with(cur, separation={"method": "watershed", "min_distance": md, "smooth_sigma": 2.0})))
    for factor, cfg in variants5:
        r = R.run("5-Ayırma", factor, cfg)
        if cfg["separation"]["method"] == "watershed":
            ws_results.append(r)
        if s5_best is None or _better(r, s5_best):
            s5_best = r
    for row in R.rows:
        if row["Deney ID"] == s5_best["id"]:
            row["Seçildi"] = "✓"
    if verbose:
        print(f"  -> 5-Ayırma için seçilen: {s5_best['id']} ({s5_best['factor']})\n")
    cur = s5_best["cfg"]

    # Aşama 6: Minimum alan son ayarı
    s6 = R.stage("6-min_area", [(f"min_area={a}", _with(cur, min_area=a)) for a in (0, 50, 100, 200, 400, 800)])
    final_greedy = s6["cfg"]

    # ---------------- Aday pipeline'lar ----------------
    A = _with(final_greedy, name="Pipeline A")
    # B: ayırma adımı tersine çevrilir (A watershed kullanıyorsa CCL, kullanmıyorsa en iyi watershed)
    if A["separation"].get("method") == "watershed":
        B = _with(A, name="Pipeline B", separation={"method": "none"})
        B_note = "A ile aynı, watershed yerine yalnızca bağlı bileşen"
    else:
        best_ws = min(ws_results, key=_key)
        B = _with(A, name="Pipeline B", separation=best_ws["cfg"]["separation"])
        B_note = "A ile aynı + distance transform watershed"
    # C: A'nın segmentasyon ailesinin karşıtı (global <-> yerel/kümeleme) içinden en iyisi
    a_family_global = A["segmentation"]["method"] in GLOBAL_SEG
    pool = [r for r in seg_results if (r["cfg"]["segmentation"]["method"] in GLOBAL_SEG) != a_family_global]
    best_alt = min(pool, key=_key)
    C = _with(A, name="Pipeline C", segmentation=best_alt["cfg"]["segmentation"])
    C_note = f"A ile aynı, segmentasyon: {best_alt['factor']}"
    candidates = [
        {"cfg": A, "note": "Aşamalı deneylerde seçilen en iyi zincir"},
        {"cfg": B, "note": B_note},
        {"cfg": C, "note": C_note},
    ]
    return R, baseline_cfg, candidates
