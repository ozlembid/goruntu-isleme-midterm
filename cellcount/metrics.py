"""Sayım performans metrikleri (Bölüm 11 ve 13).

e_i = tahmin_i - gerçek_i  (işaretli hata)
  MAE   = ortalama |e_i|                 -> ortalama kaç hücre yanılıyoruz
  RMSE  = sqrt(ortalama e_i^2)           -> büyük hataları daha çok cezalandırır
  Bias  = ortalama e_i                   -> >0 fazla sayım (aşırı bölütleme), <0 eksik sayım
  Exact = (e_i == 0) olan karelerin oranı
"""
from __future__ import annotations

import numpy as np


def count_metrics(pred, true) -> dict:
    pred = np.asarray(pred, float)
    true = np.asarray(true, float)
    e = pred - true
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "Bias": float(np.mean(e)),
        "ExactAcc": float(np.mean(e == 0)),
    }


def marker_match(labels, markers) -> dict:
    """Nesne düzeyinde kontrol (yardımcı metrik, ödevin zorunlu metriği değildir).

    Sayım hatası tek başına yanıltıcı olabilir: 3 fazla + 3 eksik nesne sayım hatası 0 verir.
    Bu yüzden TRA işaretçileri (her hücre için küçük bir etiket bölgesi) ile tespit
    edilen nesneler eşleştirilir:
      - Her işaretçinin merkezinin düştüğü tespit nesnesi bulunur.
      - TP = en az bir işaretçi içeren farklı tespit nesnesi sayısı
        (birleşmiş iki hücre -> 1 TP + 1 kaçırılan)
      - precision = TP / tespit sayısı, recall = TP / referans sayısı, F1.
    """
    import numpy as np
    from scipy import ndimage as ndi
    ids = np.unique(markers)
    ids = ids[ids > 0]
    n_obj = int(len(np.unique(labels)) - (1 if (labels == 0).any() else 0))
    if len(ids) == 0 or n_obj == 0:
        return {"precision": 0.0, "recall": 0.0, "F1": 0.0}
    cents = ndi.center_of_mass(np.ones_like(markers), markers, ids)
    hit = set()
    for (r, c) in cents:
        v = int(labels[int(round(r)), int(round(c))])
        if v > 0:
            hit.add(v)
    tp = len(hit)
    prec, rec = tp / n_obj, tp / len(ids)
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": float(prec), "recall": float(rec), "F1": float(f1)}
