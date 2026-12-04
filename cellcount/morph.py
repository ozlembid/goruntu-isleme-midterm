"""Morfolojik işlemler ve temas eden hücrelerin ayrılması (Bölüm 9).

Temel işlemler (B = yapılandırma elemanı, SE):
  erosion  : nesneleri küçültür, ince köprüleri koparır, küçük gürültüyü siler
  dilation : nesneleri büyütür, boşlukları doldurur, yakın nesneleri birleştirebilir
  opening  : erosion -> dilation. Küçük gürültü ve ince bağlantılar silinir, boyut korunur
  closing  : dilation -> erosion. Küçük delik/çatlaklar kapanır, boyut korunur
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation
from skimage.feature import peak_local_max


def make_se(size: int, shape: str = "ellipse"):
    shapes = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes[shape], (int(size), int(size)))


_OPS = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE,
        "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}


def apply_morphology(mask: np.ndarray, ops: list) -> np.ndarray:
    """ops: sırayla uygulanacak işlemler, ör. [{"op": "open", "size": 5}, {"op": "fill_holes"}]"""
    m = mask.astype(np.uint8) * 255
    for o in ops or []:
        name = o["op"]
        if name == "fill_holes":
            m = ndi.binary_fill_holes(m > 0).astype(np.uint8) * 255
            continue
        se = make_se(o.get("size", 3), o.get("shape", "ellipse"))
        m = cv2.morphologyEx(m, _OPS[name], se, iterations=int(o.get("iterations", 1)))
    return m > 0


def label_components(mask: np.ndarray, connectivity: int = 2) -> np.ndarray:
    """Bağlı bileşen etiketleme (8-komşuluk = connectivity 2)."""
    return measure.label(mask, connectivity=connectivity)


def watershed_split(mask: np.ndarray, min_distance: int = 15, smooth_sigma: float = 2.0,
                    min_peak: float = 0.0) -> np.ndarray:
    """Distance transform + marker tabanlı watershed ile temas eden hücreleri ayırır.

    1. Distance transform: her ön plan pikseline en yakın arka plan pikseline uzaklık.
       Yuvarlak hücrelerin merkezinde tepe oluşur; temas eden iki hücre iki tepe verir.
    2. Mesafe haritası hafifçe yumuşatılır (gürültülü sınırlar sahte tepe üretmesin).
    3. peak_local_max: birbirinden en az min_distance piksel uzak yerel maksimumlar
       işaretçi (marker) olur. min_peak > 0 ise mesafe değeri bundan küçük tepeler
       (yani çok ince/küçük çıkıntılar) işaretçi sayılmaz.
    4. -distance üzerinde watershed: her işaretçiden "su basılır", havzaların
       birleştiği yerde sınır oluşur -> her hücre ayrı bir etiket alır.
    """
    dist = ndi.distance_transform_edt(mask)
    if smooth_sigma and smooth_sigma > 0:
        dist = ndi.gaussian_filter(dist, smooth_sigma)
    cc = measure.label(mask, connectivity=2)
    coords = peak_local_max(dist, min_distance=int(min_distance), labels=cc,
                            threshold_abs=float(min_peak) if min_peak else None,
                            exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    # İşaretçisi olmayan bileşen kaybolmasın: o bileşenin mesafe maksimumuna bir işaretçi koy
    have = set(np.unique(cc[markers > 0]).tolist())
    nxt = len(coords) + 1
    for region in measure.regionprops(cc):
        if region.label not in have:
            rc = region.coords[np.argmax(dist[region.coords[:, 0], region.coords[:, 1]])]
            markers[rc[0], rc[1]] = nxt
            nxt += 1
    return segmentation.watershed(-dist, markers, mask=mask)


def filter_labels_by_area(labels: np.ndarray, min_area: int) -> np.ndarray:
    if not min_area:
        return labels
    areas = np.bincount(labels.ravel())
    small = np.where(areas < min_area)[0]
    small = small[small != 0]
    out = labels.copy()
    out[np.isin(out, small)] = 0
    return out
