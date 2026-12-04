"""Klasik görüntü işleme ile hücre sayımı (Fluo-N2DH-GOWT1).

Modüller:
    config      : sabitler (seed, yollar, dosya adları)
    data        : veri setinin indirilmesi, görüntü ve referans okuma
    selection   : seed ile tekrarlanabilir kare seçimi
    preprocess  : yoğunluk dönüşümleri ve filtreler
    segment     : eşikleme / kümeleme ile ikili maske üretimi
    morph       : morfolojik işlemler ve watershed ile nesne ayırma
    pipeline    : konfigürasyon (dict) ile çalışan genel pipeline
    metrics     : MAE, RMSE, Bias, Exact-count Accuracy
    experiments : kontrollü deneyler ve aday pipeline üretimi
    figures     : rapor şekilleri
"""
