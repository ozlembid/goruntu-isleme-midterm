"""Ödevin aşamalarını uçtan uca çalıştıran adımlar.

  step1_select_frames      -> selected_frames.csv            (Bölüm 3)
  step2_references         -> results/reference_counts_devval.csv (Bölüm 4, yalnızca dev+val)
  step3_experiments        -> experiments.csv, results/candidates.json (Bölüm 5-10)
  step4_validate_and_freeze-> validation_results.csv, final_pipeline.json (Bölüm 11)
  step5_predict_test_locked-> test_predictions_locked.csv    (Bölüm 12, referans OKUNMAZ)
     >>> Bu noktada GitHub'a ayrı commit atılır <<<
  step6_evaluate_test      -> test_results.csv, results/test_summary.csv, zamansal grafikler (Bölüm 13-14)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from . import config, data, experiments, metrics, pipeline, selection


def _ddir():
    return data.dataset_dir()


def _sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _versions() -> dict:
    import cv2, scipy, skimage, matplotlib
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "scikit-image": skimage.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__}


# ------------------------------------------------------------------ Bölüm 3
def step1_select_frames(overwrite: bool = False) -> pd.DataFrame:
    """Seçim bir kez yapılır; dosya varsa (ve overwrite=False) aynen okunur.
    Böylece algoritma başarısına göre yeniden seçim yapılamaz."""
    if config.SELECTED_FRAMES_CSV.exists() and not overwrite:
        df = pd.read_csv(config.SELECTED_FRAMES_CSV, dtype={"sequence": str, "block": str}).fillna("")
        print(f"Mevcut seçim okundu: {config.SELECTED_FRAMES_CSV.name}")
        return df
    ddir = _ddir()
    f1, f2 = data.list_frames(ddir, "01"), data.list_frames(ddir, "02")
    df = selection.select_frames(f1, f2, config.SEED)
    errs = selection.check_selection(df)
    if errs:
        raise RuntimeError("; ".join(errs))
    df["filename"] = [f"{s}/{data.image_filename(ddir, s, f)}" for s, f in zip(df.sequence, df.frame)]
    df = df[["group", "sequence", "frame", "filename", "block", "seed", "attempt"]]
    df.to_csv(config.SELECTED_FRAMES_CSV, index=False)
    print(f"Seed={config.SEED}; sekans 01: {len(f1)} kare, sekans 02: {len(f2)} kare")
    print(df.groupby("group").frame.apply(list))
    return df


# ------------------------------------------------------------------ Bölüm 4
def step2_references(selected: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca geliştirme + doğrulama referans sayıları (test referansı burada okunmaz)."""
    ddir = _ddir()
    rows = []
    for r in selected[selected.group.isin(["development", "validation"])].itertuples():
        seq = str(r.sequence).zfill(2)
        n = data.reference_count(ddir, seq, int(r.frame))
        rows.append({"group": r.group, "sequence": seq, "frame": int(r.frame), "ref_count": n,
                     "note": "" if n is not None else "TRA anotasyonu yok"})
    df = pd.DataFrame(rows)
    config.ensure_dirs()
    df.to_csv(config.RESULTS_DIR / "reference_counts_devval.csv", index=False)
    return df


# ------------------------------------------------------------------ Bölüm 5-10
def step3_experiments(selected: pd.DataFrame, verbose=True):
    ddir = _ddir()
    dev = experiments.load_group(ddir, selected, "development")
    match_ref = experiments.choose_match_reference(dev)
    ctx = experiments.make_ctx(ddir, match_ref)
    runner, baseline_cfg, candidates = experiments.run_all_experiments(dev, ctx, verbose)
    table = runner.table()
    table.to_csv(config.EXPERIMENTS_CSV, index=False)
    pd.DataFrame(runner.per_image).to_csv(config.RESULTS_DIR / "experiments_per_image.csv", index=False)
    cand = {"match_reference": match_ref, "baseline": baseline_cfg, "candidates": candidates}
    with open(config.RESULTS_DIR / "candidates.json", "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)
    return table, cand


# ------------------------------------------------------------------ Bölüm 11
def step4_validate_and_freeze(selected: pd.DataFrame, cand: dict | None = None) -> pd.DataFrame:
    ddir = _ddir()
    if cand is None:
        cand = json.load(open(config.RESULTS_DIR / "candidates.json", encoding="utf-8"))
    val = experiments.load_group(ddir, selected, "validation")
    ctx = experiments.make_ctx(ddir, cand["match_reference"])
    rows, per_img = [], []
    entries = [{"cfg": cand["baseline"], "note": "Otsu + bağlı bileşen (sabit)"}] + cand["candidates"]
    for e in entries:
        cfg = e["cfg"]
        m = experiments.evaluate(cfg, val, ctx)
        rows.append({"Pipeline": cfg["name"], "Validation MAE": round(m["MAE"], 3),
                     "Validation RMSE": round(m["RMSE"], 3), "Validation Bias": round(m["Bias"], 3),
                     "Validation F1 (işaretçi)": round(m["F1"], 3),
                     "Ortalama süre (s)": round(m["mean_time_s"], 4),
                     "Karmaşıklık (adım)": pipeline.complexity(cfg), "Açıklama": e["note"],
                     "Seçim": ""})
        for it, p in zip(val, m["preds"]):
            per_img.append({"Pipeline": cfg["name"], "frame": it["frame"], "ref": it["ref"], "pred": p})
    df = pd.DataFrame(rows)
    cands = df[df.Pipeline != "Baseline"].copy()
    # Seçim kuralı: geçerli (F1 >= MIN_VALID_F1) adaylar arasında en düşük MAE;
    # eşitlikte RMSE, sonra süre, sonra karmaşıklık
    cands["_invalid"] = ~(cands["Validation F1 (işaretçi)"] >= experiments.MIN_VALID_F1)
    cands = cands.sort_values(["_invalid", "Validation MAE", "Validation RMSE", "Ortalama süre (s)", "Karmaşıklık (adım)"])
    winner = cands.iloc[0].Pipeline
    df.loc[df.Pipeline == winner, "Seçim"] = "✓ Nihai"
    df.to_csv(config.VALIDATION_CSV, index=False)
    pd.DataFrame(per_img).to_csv(config.RESULTS_DIR / "validation_per_image.csv", index=False)

    final_cfg = next(e["cfg"] for e in cand["candidates"] if e["cfg"]["name"] == winner)
    final = {
        "seed": config.SEED,
        "dataset": config.DATASET_NAME,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "selection_rule": "valid (marker F1 >= %.2f) candidates; min validation MAE; ties: RMSE, mean time, complexity" % experiments.MIN_VALID_F1,
        "final_pipeline": final_cfg,
        "baseline": cand["baseline"],
        "match_reference": cand["match_reference"],
        "software_versions": _versions(),
    }
    with open(config.FINAL_PIPELINE_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"\nNihai pipeline: {winner} -> {config.FINAL_PIPELINE_JSON.name} kaydedildi")
    return df


# ------------------------------------------------------------------ Bölüm 12
def step5_predict_test_locked(selected: pd.DataFrame) -> pd.DataFrame:
    """Kilitli test tahmini. Bu fonksiyon test referans dosyalarını OKUMAZ
    (load_group(..., with_reference=False))."""
    if config.TEST_LOCKED_CSV.exists():
        raise RuntimeError(f"{config.TEST_LOCKED_CSV.name} zaten var. Kilitli tahminler değiştirilemez.")
    ddir = _ddir()
    final = json.load(open(config.FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = experiments.make_ctx(ddir, final["match_reference"])
    test = experiments.load_group(ddir, selected, "test", with_reference=False)
    assert all("ref" not in it for it in test)
    rows = []
    for it in test:
        cb, tb = pipeline.timed_count(it["image"], final["baseline"], ctx)
        cf, tf = pipeline.timed_count(it["image"], final["final_pipeline"], ctx)
        rows.append({"block": it["block"], "sequence": it["sequence"], "frame": it["frame"],
                     "baseline_pred": cb, "final_pred": cf,
                     "baseline_time_s": round(tb, 4), "final_time_s": round(tf, 4)})
    df = pd.DataFrame(rows)
    df["final_pipeline_sha256"] = _sha256(config.FINAL_PIPELINE_JSON)
    df.to_csv(config.TEST_LOCKED_CSV, index=False)
    print(df.to_string(index=False))
    print("\n>>> ŞİMDİ GitHub'a ayrı bir commit at (README'deki 'Kilit commit'i' adımı). <<<")
    return df


# ------------------------------------------------------------------ Bölüm 13-14
def step6_evaluate_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not config.TEST_LOCKED_CSV.exists():
        raise RuntimeError("Önce kilitli test tahminleri üretilmeli (step5).")
    locked = pd.read_csv(config.TEST_LOCKED_CSV, dtype={"sequence": str})
    h = _sha256(config.FINAL_PIPELINE_JSON)
    if not (locked.final_pipeline_sha256 == h).all():
        raise RuntimeError("final_pipeline.json kilitten sonra değişmiş! Değerlendirme yapılamaz.")
    ddir = _ddir()
    locked["sequence"] = locked.sequence.str.zfill(2)
    locked["true_count"] = [data.reference_count(ddir, s, int(f)) for s, f in zip(locked.sequence, locked.frame)]
    locked["baseline_abs_err"] = (locked.baseline_pred - locked.true_count).abs()
    locked["final_abs_err"] = (locked.final_pred - locked.true_count).abs()
    out = locked[["block", "sequence", "frame", "true_count", "baseline_pred", "final_pred",
                  "baseline_abs_err", "final_abs_err", "baseline_time_s", "final_time_s"]]
    out.to_csv(config.TEST_RESULTS_CSV, index=False)
    summ = []
    for name, col, tcol in (("Baseline", "baseline_pred", "baseline_time_s"),
                            ("Nihai pipeline", "final_pred", "final_time_s")):
        m = metrics.count_metrics(out[col], out.true_count)
        summ.append({"Yöntem": name, "MAE": round(m["MAE"], 3), "RMSE": round(m["RMSE"], 3),
                     "Bias": round(m["Bias"], 3), "Exact-count Accuracy": round(m["ExactAcc"], 3),
                     "Ortalama süre (s)": round(out[tcol].mean(), 4)})
    summ = pd.DataFrame(summ)
    summ.to_csv(config.RESULTS_DIR / "test_summary.csv", index=False)
    print(out.to_string(index=False))
    print()
    print(summ.to_string(index=False))
    return out, summ


# ------------------------------------------------------------------ Şekiller
def figures_dev(selected: pd.DataFrame):
    """Şekil 1-4 ve deney grafiği. Yalnızca geliştirme/doğrulama verisi kullanılır."""
    from . import figures
    ddir = _ddir()
    final = json.load(open(config.FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = experiments.make_ctx(ddir, final["match_reference"])
    dev = experiments.load_group(ddir, selected, "development")
    # Temsilî görüntü: referans sayısı medyan olan geliştirme karesi
    it = sorted(dev, key=lambda d: d["ref"])[len(dev) // 2]
    mk = data.reference_labels(ddir, it["sequence"], it["frame"])
    figures.fig1_flowchart(final["final_pipeline"])
    figures.fig2_intensity(it["image"], ctx, f"(geliştirme karesi {it['frame']})")
    figures.fig_filters(it["image"], final["final_pipeline"], ctx)
    figures.fig3_seg_morph(it["image"], final["final_pipeline"], ctx, mk, it["ref"])
    figures.fig4_stages(it["image"], final["final_pipeline"], ctx, mk, it["ref"])
    # Bölüm 5: baseline segmentasyon çıktısı ve tespit edilen nesneler
    figures.fig4_stages(it["image"], final["baseline"], ctx, mk, it["ref"], fname="fig_baseline_output.png")
    figures.fig_experiments()


def figures_test():
    """Şekil 5-6. Yalnızca kilitli tahminler ve test değerlendirmesinden SONRA çağrılır."""
    from . import figures
    ddir = _ddir()
    final = json.load(open(config.FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = experiments.make_ctx(ddir, final["match_reference"])
    figures.fig5_temporal()
    figures.fig6_examples(final, ctx)
