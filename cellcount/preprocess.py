"""Yoğunluk dönüşümleri (Bölüm 6) ve uzamsal filtreler (Bölüm 7).

Bütün fonksiyonlar uint8 (0-255) görüntü alır ve uint8 döndürür. OpenCV'nin
eşikleme/filtre fonksiyonları en kararlı biçimde uint8 ile çalışır.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import exposure


# --------------------------------------------------------------------------
# Bit derinliği dönüşümü
# --------------------------------------------------------------------------
def to_uint8(img: np.ndarray) -> np.ndarray:
    """Ham görüntüyü uint8'e çevirir.

    Bu bir kontrast iyileştirmesi DEĞİLDİR: minimum çıkarılmaz, kırpma yapılmaz,
    görüntü yalnızca kendi maksimumuna göre doğrusal ölçeklenir (0 -> 0).
    Böylece "dönüşüm uygulanmayan orijinal görüntü" histogram şeklini korur.
    """
    if img.dtype == np.uint8:
        return img.copy()
    f = img.astype(np.float64)
    m = f.max()
    if m <= 0:
        return np.zeros(img.shape, np.uint8)
    return np.clip(np.round(f / m * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Yoğunluk dönüşümleri
# --------------------------------------------------------------------------
def contrast_stretch(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> np.ndarray:
    """Doğrusal kontrast germe: [p_low, p_high] yüzdelik aralığı 0-255'e yayılır.
    Yüzdelikler kullanılarak tek tük aşırı parlak pikseller etkisizleşir."""
    lo, hi = np.percentile(img, (p_low, p_high))
    if hi <= lo:
        return img.copy()
    out = exposure.rescale_intensity(img.astype(np.float64), in_range=(lo, hi), out_range=(0, 255))
    return out.astype(np.uint8)


def hist_equalize(img: np.ndarray) -> np.ndarray:
    """Global histogram eşitleme: kümülatif dağılım (CDF) ile düzgün histograma yaklaştırır.
    Arka plan baskın olduğunda arka plan gürültüsünü de güçlendirebilir."""
    return cv2.equalizeHist(img)


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: görüntü tile x tile bölgeye ayrılır, her bölgede kırpma sınırlı
    histogram eşitleme yapılır. clip büyüdükçe kontrast (ve gürültü) artar."""
    c = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    return c.apply(img)


def hist_match(img: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Histogram eşleme: görüntünün histogramı referans görüntüninkine benzetilir.
    Referans görüntü YALNIZCA geliştirme kümesinden seçilir (ödev kuralı)."""
    out = exposure.match_histograms(img, reference)
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma_correct(img: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """Gamma düzeltmesi (gamma<1 koyu bölgeleri aydınlatır)."""
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut)


def apply_intensity(img: np.ndarray, cfg: dict, ctx: dict | None = None) -> np.ndarray:
    m = cfg.get("method", "none")
    if m == "none":
        return img
    if m == "stretch":
        return contrast_stretch(img, cfg.get("p_low", 1.0), cfg.get("p_high", 99.5))
    if m == "histeq":
        return hist_equalize(img)
    if m == "clahe":
        return clahe(img, cfg.get("clip", 2.0), cfg.get("tile", 8))
    if m == "match":
        ref = (ctx or {}).get("match_reference")
        if ref is None:
            raise ValueError("histogram matching için ctx['match_reference'] gerekli")
        return hist_match(img, ref)
    if m == "gamma":
        return gamma_correct(img, cfg.get("gamma", 0.7))
    raise ValueError(f"bilinmeyen yoğunluk yöntemi: {m}")


# --------------------------------------------------------------------------
# Filtreler
# --------------------------------------------------------------------------
def gaussian(img, ksize: int = 5, sigma: float = 0.0):
    """Gaussian yumuşatma. sigma=0 ise OpenCV sigma'yı kernel boyutundan hesaplar
    (sigma = 0.3*((k-1)*0.5 - 1) + 0.8)."""
    return cv2.GaussianBlur(img, (int(ksize), int(ksize)), float(sigma))


def median(img, ksize: int = 5):
    """Median filtre: tuz-biber gürültüsünde etkili, kenarları Gaussian'dan iyi korur."""
    return cv2.medianBlur(img, int(ksize))


def bilateral(img, d: int = 9, sigma_color: float = 50, sigma_space: float = 9):
    """Bilateral filtre: hem uzamsal hem yoğunluk benzerliğine göre ağırlıklandırır,
    kenarları koruyarak yumuşatır."""
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def sharpen_laplacian(img):
    """Konvolüsyon tabanlı keskinleştirme: f - laplacian(f) çekirdeği
       [[0,-1,0],[-1,5,-1],[0,-1,0]]."""
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return cv2.filter2D(img, -1, k)


def unsharp(img, ksize: int = 5, amount: float = 1.0):
    """Unsharp masking: f + amount * (f - gaussian(f)). Gaussian da bir konvolüsyon
    olduğu için konvolüsyon tabanlı keskinleştirmedir."""
    blur = cv2.GaussianBlur(img, (int(ksize), int(ksize)), 0).astype(np.float32)
    out = img.astype(np.float32) + amount * (img.astype(np.float32) - blur)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_filter(img: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "none")
    if m == "none":
        return img
    if m == "gaussian":
        return gaussian(img, cfg.get("ksize", 5), cfg.get("sigma", 0.0))
    if m == "median":
        return median(img, cfg.get("ksize", 5))
    if m == "bilateral":
        return bilateral(img, cfg.get("d", 9), cfg.get("sigma_color", 50), cfg.get("sigma_space", 9))
    if m == "laplacian_sharpen":
        return sharpen_laplacian(img)
    if m == "unsharp":
        return unsharp(img, cfg.get("ksize", 5), cfg.get("amount", 1.0))
    raise ValueError(f"bilinmeyen filtre: {m}")


def apply_filters(img: np.ndarray, cfgs) -> np.ndarray:
    """Filtre zinciri (liste) ya da tek filtre (dict)."""
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    for c in cfgs:
        img = apply_filter(img, c)
    return img
