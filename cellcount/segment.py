"""Segmentasyon yöntemleri (Bölüm 8). Hepsi uint8 görüntü alır ve
bool ikili maske (True = hücre) döndürür. Floresan görüntüde hücreler
arka plandan PARLAKTIR.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import filters


def fixed_threshold(img, T: int = 40):
    """Sabit eşik: piksel > T ise ön plan. T geliştirme verisinden seçilir;
    görüntüler arası parlaklık değişirse sabit eşik kırılgandır."""
    return img > T


def otsu(img):
    """Otsu: sınıflar arası varyansı en büyük yapan global eşiği bulur.
    Histogram iki tepeli (arka plan + hücre) ise iyi çalışır."""
    T, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img > T


def triangle(img):
    """Üçgen yöntemi: tek baskın tepe (arka plan) ve uzun kuyruk olan histogramlarda uygundur."""
    T, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    return img > T


def li(img):
    """Li minimum çapraz entropi eşiği (iteratif)."""
    return img > filters.threshold_li(img)


def adaptive(img, block: int = 101, C: float = -5, method: str = "gaussian", global_floor: float = 0.0):
    """Adaptif eşik: her piksel için eşik, block x block komşuluğunun (ağırlıklı)
    ortalaması - C'dir. C negatifse piksel komşuluk ortalamasından |C| kadar
    parlak olmalıdır. Düzensiz arka planda global eşikten iyidir; block hücre
    boyutundan büyük seçilmelidir, yoksa hücrelerin içi boş kalır."""
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    b = int(block) | 1  # tek sayı olmalı
    out = cv2.adaptiveThreshold(img, 255, m, cv2.THRESH_BINARY, b, float(C)) > 0
    if global_floor and global_floor > 0:
        # Hibrit: düz arka planda adaptif eşik gürültüyü ön plan sanar. Pikselin ayrıca
        # global Otsu eşiğinin global_floor katından parlak olması istenir.
        T, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out &= img > global_floor * T
    return out


def kmeans(img, k: int = 3, attempts: int = 3, seed: int = 0):
    """K-means yoğunluk kümelemesi: pikseller k kümeye ayrılır, en koyu küme
    arka plan, diğerleri ön plan kabul edilir (k=3: arka plan / sönük hücre / parlak hücre)."""
    data = img.reshape(-1, 1).astype(np.float32)
    # hız için alt örnekleme ile merkezleri bul, sonra tüm piksellere ata
    rng = np.random.default_rng(seed)
    sample = data[rng.choice(len(data), size=min(len(data), 50000), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(sample, int(k), None, crit, attempts, cv2.KMEANS_PP_CENTERS)
    centers = np.sort(centers.ravel())
    # en koyu merkez ile bir sonraki arasındaki orta nokta = eşik
    T = (centers[0] + centers[1]) / 2.0
    return img > T


def apply_segmentation(img: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "otsu")
    if m == "fixed":
        return fixed_threshold(img, cfg.get("T", 40))
    if m == "otsu":
        return otsu(img)
    if m == "triangle":
        return triangle(img)
    if m == "li":
        return li(img)
    if m == "adaptive":
        return adaptive(img, cfg.get("block", 101), cfg.get("C", -5), cfg.get("adaptive_method", "gaussian"),
                        cfg.get("global_floor", 0.0))
    if m == "kmeans":
        return kmeans(img, cfg.get("k", 3))
    raise ValueError(f"bilinmeyen segmentasyon: {m}")
