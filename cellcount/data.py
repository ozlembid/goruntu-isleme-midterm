"""Veri setinin indirilmesi, görüntülerin ve referans sayıların okunması.

Klasör yapısı (Cell Tracking Challenge eğitim arşivi):
    Fluo-N2DH-GOWT1/
        01/t000.tif ... t091.tif          -> sekans 01 görüntüleri
        02/t000.tif ...                   -> sekans 02 görüntüleri
        01_GT/TRA/man_track000.tif ...    -> sekans 01 takip (tracking) anotasyonları
        02_GT/TRA/man_track000.tif ...
        01_GT/SEG/, 02_GT/SEG/            -> yalnızca bazı karelerde piksel maskeleri (kullanmıyoruz)

TRA görüntülerinde her hücre farklı bir pozitif tamsayı (kimlik) ile işaretlidir,
0 arka plandır. Bu yüzden bir karedeki referans hücre sayısı =
sıfır dışındaki farklı etiketlerin sayısıdır (ödev Bölüm 4).
"""
from __future__ import annotations

import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from . import config

_FRAME_RE = re.compile(r"^t(\d+)\.tif$")


def dataset_dir(root: Path | None = None) -> Path:
    root = Path(root) if root else config.DATA_ROOT
    return root / config.DATASET_NAME


def download_dataset(root: Path | None = None) -> Path:
    """Veri seti yoksa resmî bağlantıdan indirir ve açar. Varsa hiçbir şey yapmaz."""
    root = Path(root) if root else config.DATA_ROOT
    ddir = dataset_dir(root)
    if (ddir / "01").is_dir() and (ddir / "02").is_dir():
        print(f"Veri seti zaten mevcut: {ddir}")
        return ddir
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / f"{config.DATASET_NAME}.zip"
    if not zpath.exists():
        print(f"İndiriliyor: {config.DATASET_URL}")
        urllib.request.urlretrieve(config.DATASET_URL, zpath)
    print("Arşiv açılıyor...")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(root)
    return ddir


def list_frames(ddir: Path, seq: str) -> list[int]:
    """Bir sekanstaki kare numaralarını (sıralı) döndürür."""
    frames = []
    for p in (Path(ddir) / seq).iterdir():
        m = _FRAME_RE.match(p.name)
        if m:
            frames.append(int(m.group(1)))
    return sorted(frames)


def _digits(ddir: Path, seq: str) -> int:
    for p in (Path(ddir) / seq).iterdir():
        m = _FRAME_RE.match(p.name)
        if m:
            return len(m.group(1))
    return 3


def image_filename(ddir: Path, seq: str, t: int) -> str:
    return f"t{t:0{_digits(ddir, seq)}d}.tif"


def image_path(ddir: Path, seq: str, t: int) -> Path:
    return Path(ddir) / seq / image_filename(ddir, seq, t)


def tra_path(ddir: Path, seq: str, t: int) -> Path:
    return Path(ddir) / f"{seq}_GT" / "TRA" / f"man_track{t:0{_digits(ddir, seq)}d}.tif"


def read_image(path: Path) -> np.ndarray:
    img = tifffile.imread(str(path))
    return np.squeeze(img)


def load_frame(ddir: Path, seq: str, t: int) -> np.ndarray:
    """Ham görüntüyü (orijinal veri tipinde) okur."""
    return read_image(image_path(ddir, seq, t))


def reference_count(ddir: Path, seq: str, t: int) -> int | None:
    """TRA etiket görüntüsündeki farklı pozitif kimliklerin sayısı.

    Anotasyon dosyası yoksa None döner (raporda açıklanmalı)."""
    p = tra_path(ddir, seq, t)
    if not p.exists():
        return None
    lab = read_image(p)
    ids = np.unique(lab)
    return int(np.count_nonzero(ids))


def reference_labels(ddir: Path, seq: str, t: int) -> np.ndarray | None:
    p = tra_path(ddir, seq, t)
    return read_image(p) if p.exists() else None
