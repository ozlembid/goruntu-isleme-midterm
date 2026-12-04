"""Konfigürasyon (dict) ile tanımlanan genel hücre sayım pipeline'ı.

Bir pipeline şu sırayla çalışır:
    ham görüntü -> uint8 -> yoğunluk dönüşümü -> filtre(ler) -> segmentasyon
    -> morfolojik işlemler -> (isteğe bağlı) watershed ile ayırma
    -> küçük nesne eleme -> etiketleme -> sayım

Örnek konfigürasyon:
    {
      "name": "Pipeline A",
      "intensity":   {"method": "clahe", "clip": 2.0, "tile": 8},
      "filters":     [{"method": "gaussian", "ksize": 5}],
      "segmentation": {"method": "otsu"},
      "morphology":  [{"op": "open", "size": 5}, {"op": "fill_holes"}],
      "separation":  {"method": "watershed", "min_distance": 15, "smooth_sigma": 2},
      "min_area": 100
    }
Konfigürasyonun JSON olarak saklanabilmesi, final_pipeline.json ile
pipeline'ın birebir yeniden üretilebilmesini sağlar.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from . import morph, preprocess, segment

BASELINE_TEMPLATE = {
    "name": "Baseline",
    "intensity": {"method": "none"},
    "filters": [],
    "segmentation": {"method": "otsu"},
    "morphology": [],
    "separation": {"method": "none"},
    "min_area": 0,
}


def normalize_cfg(cfg: dict) -> dict:
    c = copy.deepcopy(BASELINE_TEMPLATE)
    c.update(copy.deepcopy(cfg))
    if isinstance(c.get("filters"), dict):
        c["filters"] = [c["filters"]]
    return c


def run_pipeline(raw: np.ndarray, cfg: dict, ctx: dict | None = None, keep_stages: bool = False) -> dict:
    cfg = normalize_cfg(cfg)
    stages = {}
    img = preprocess.to_uint8(raw)
    if keep_stages:
        stages["0_original"] = img
    img = preprocess.apply_intensity(img, cfg["intensity"], ctx)
    if keep_stages:
        stages["1_intensity"] = img
    img = preprocess.apply_filters(img, cfg["filters"])
    if keep_stages:
        stages["2_filter"] = img
    mask = segment.apply_segmentation(img, cfg["segmentation"])
    if keep_stages:
        stages["3_segmentation"] = mask
    mask = morph.apply_morphology(mask, cfg["morphology"])
    if keep_stages:
        stages["4_morphology"] = mask
    sep = cfg["separation"]
    if sep.get("method", "none") == "watershed":
        labels = morph.watershed_split(mask, sep.get("min_distance", 15),
                                       sep.get("smooth_sigma", 2.0), sep.get("min_peak", 0.0))
    else:
        labels = morph.label_components(mask)
    labels = morph.filter_labels_by_area(labels, cfg.get("min_area", 0))
    if keep_stages:
        stages["5_labels"] = labels
    count = int(len(np.unique(labels)) - (1 if (labels == 0).any() else 0))
    return {"count": count, "labels": labels, "stages": stages}


def timed_count(raw, cfg, ctx=None):
    """Sayım + süre (saniye). Süreye dosya okuma dahil değildir."""
    t0 = time.perf_counter()
    out = run_pipeline(raw, cfg, ctx)
    return out["count"], time.perf_counter() - t0


# --------------------------------------------------------------------------
# Tablolar için kısa açıklamalar
# --------------------------------------------------------------------------
def _fmt_params(d: dict, skip=("method", "op")) -> str:
    return ",".join(f"{k}={v}" for k, v in d.items() if k not in skip)


def describe_intensity(c):
    p = _fmt_params(c["intensity"])
    return c["intensity"]["method"] + (f"({p})" if p else "")


def describe_filters(c):
    if not c["filters"]:
        return "none"
    return " + ".join(f["method"] + (f"({_fmt_params(f)})" if _fmt_params(f) else "") for f in c["filters"])


def describe_segmentation(c):
    p = _fmt_params(c["segmentation"])
    return c["segmentation"]["method"] + (f"({p})" if p else "")


def describe_morphology(c):
    parts = []
    for o in c["morphology"]:
        parts.append(o["op"] + (f"{o['size']}" if "size" in o else ""))
    s = " > ".join(parts) if parts else "none"
    sep = c["separation"]
    if sep.get("method") == "watershed":
        s += f" | watershed(md={sep.get('min_distance')},σ={sep.get('smooth_sigma')})"
    return s


def complexity(c) -> int:
    """Eşitlik bozma için kaba karmaşıklık: uygulanan işlem adımı sayısı."""
    c = normalize_cfg(c)
    n = 1  # segmentasyon
    n += c["intensity"]["method"] != "none"
    n += len(c["filters"])
    n += len(c["morphology"])
    n += c["separation"].get("method") == "watershed"
    n += bool(c.get("min_area"))
    return int(n)
