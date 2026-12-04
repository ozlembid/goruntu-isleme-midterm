"""Rapordaki zorunlu tabloları (Tablo 1-5) CSV dosyalarından Markdown olarak üretir.
Çıktı: results/report_tables.md  -> rapora kopyalanabilir (Word/Docs'a yapıştırılabilir)."""
from __future__ import annotations

import json

import pandas as pd

from . import config


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def build(include_test: bool = True) -> str:
    out = []
    sel = pd.read_csv(config.SELECTED_FRAMES_CSV, dtype={"sequence": str}).fillna("")
    refs = config.RESULTS_DIR / "reference_counts_devval.csv"
    if refs.exists():
        r = pd.read_csv(refs, dtype={"sequence": str})[["frame", "group", "ref_count"]]
        sel = sel.merge(r, on=["group", "frame"], how="left")
        sel["ref_count"] = sel["ref_count"].astype("Int64")
    t1 = sel[["group", "sequence", "frame", "filename", "block"] + (["ref_count"] if "ref_count" in sel else [])]
    out.append(f"### Tablo 1. Rastgele seçilen görüntüler ve veri grupları (seed = {config.SEED})\n\n" + _md(t1))

    exp = pd.read_csv(config.EXPERIMENTS_CSV).drop(columns=["Param. (JSON)"])
    out.append("### Tablo 2. Kontrollü deneyler (geliştirme kümesi, n=10)\n\n" + _md(exp))

    val = pd.read_csv(config.VALIDATION_CSV)
    out.append("### Tablo 3. Aday pipeline'ların doğrulama performansı (n=5)\n\n" + _md(val))
    final = json.load(open(config.FINAL_PIPELINE_JSON, encoding="utf-8"))
    out.append("Nihai pipeline parametreleri:\n\n```json\n" +
               json.dumps(final["final_pipeline"], ensure_ascii=False, indent=2) + "\n```")

    if include_test and config.TEST_RESULTS_CSV.exists():
        tr = pd.read_csv(config.TEST_RESULTS_CSV)
        out.append("### Tablo 4. Test kareleri: gerçek ve tahmin edilen hücre sayıları\n\n" + _md(
            tr[["block", "frame", "true_count", "baseline_pred", "final_pred", "baseline_abs_err", "final_abs_err"]]
            .rename(columns={"block": "Blok", "frame": "Kare", "true_count": "Gerçek sayı",
                             "baseline_pred": "Baseline tahmini", "final_pred": "Nihai tahmin",
                             "baseline_abs_err": "Baseline mutlak hata", "final_abs_err": "Nihai mutlak hata"})))
        sm = pd.read_csv(config.RESULTS_DIR / "test_summary.csv")
        out.append("### Tablo 5. Baseline ve nihai pipeline test performansı (n=15)\n\n" + _md(sm))
    text = "\n\n".join(out) + "\n"
    (config.RESULTS_DIR / "report_tables.md").write_text(text, encoding="utf-8")
    print(f"kaydedildi: results/report_tables.md")
    return text
