"""SADECE KOD TESTİ İÇİN sentetik, GOWT1 benzeri veri seti üretir.

Gerçek veri setiyle aynı klasör yapısını kurar (01/, 02/, 01_GT/TRA, 02_GT/TRA),
böylece pipeline gerçek veriyi indirmeden uçtan uca denenebilir.
Rapor sonuçları için KESİNLİKLE kullanılmaz.

Kullanım: python tools/make_synthetic_dataset.py /tmp/synth
"""
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi


def make_sequence(root: Path, seq: str, n_frames=92, size=1024, n_cells=28, seed=0):
    rng = np.random.default_rng(seed)
    (root / seq).mkdir(parents=True, exist_ok=True)
    (root / f"{seq}_GT" / "TRA").mkdir(parents=True, exist_ok=True)
    pos = rng.uniform(80, size - 80, (n_cells, 2))
    # bazı hücreleri birbirine yapıştır
    for i in range(0, 8, 2):
        pos[i + 1] = pos[i] + np.array([34, 10])
    rad = rng.uniform(16, 28, n_cells)
    bright = rng.uniform(0.25, 1.0, n_cells)
    vel = rng.normal(0, 0.8, (n_cells, 2))
    yy, xx = np.mgrid[0:size, 0:size]
    bg = 0.05 + 0.04 * (xx / size) + 0.03 * (yy / size)
    alive = np.ones(n_cells, bool)
    for t in range(n_frames):
        if t == 40:
            alive[-3:] = False  # birkaç hücre görüntüden çıkar
        pos += vel
        pos = np.clip(pos, 30, size - 30)
        img = bg.copy()
        tra = np.zeros((size, size), np.uint16)
        for i in range(n_cells):
            if not alive[i]:
                continue
            cy, cx = pos[i]
            r = rad[i]
            d2 = ((yy - cy) / (r * 1.1)) ** 2 + ((xx - cx) / r) ** 2
            cell = (d2 <= 1).astype(float)
            img += bright[i] * 0.6 * cell * (0.8 + 0.2 * np.cos(d2 * 3))
            tra[((yy - cy) ** 2 + (xx - cx) ** 2) <= 16] = i + 1
        img = ndi.gaussian_filter(img, 1.5)
        img += rng.normal(0, 0.02, img.shape)
        img = np.clip(img * 3000, 0, 65535).astype(np.uint16)
        tifffile.imwrite(root / seq / f"t{t:03d}.tif", img)
        tifffile.imwrite(root / f"{seq}_GT" / "TRA" / f"man_track{t:03d}.tif", tra)


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "Fluo-N2DH-GOWT1"
    make_sequence(out, "01", seed=1)
    make_sequence(out, "02", seed=2)
    print("sentetik veri:", out)
