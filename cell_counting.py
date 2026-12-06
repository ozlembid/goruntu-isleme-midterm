"""cell_counting.py — Klasik görüntü işleme ile hücre sayımı (Fluo-N2DH-GOWT1).

Projenin bütün kodu bu tek dosyadadır. main.ipynb bu dosyayı içe aktarır:

    import cell_counting as cc

Bölümler (dosya içinde sırayla):
    CONFIG        sabitler: seed, yollar, dosya adları
    DATA          veri setinin indirilmesi, görüntü ve referans (TRA) okuma
    SELECTION     seed ile tekrarlanabilir kare seçimi
    PREPROCESS    yoğunluk dönüşümleri ve uzamsal filtreler
    SEGMENT       eşikleme / kümeleme ile ikili maske
    MORPH         morfolojik işlemler, bağlı bileşen, watershed
    PIPELINE      konfigürasyon (dict) ile çalışan genel pipeline
    METRICS       MAE, RMSE, Bias, Exact-count Accuracy, işaretçi F1
    EXPERIMENTS   kontrollü deneyler ve aday pipeline üretimi
    WORKFLOW      ödevin adımları (seçim -> deney -> doğrulama -> kilit -> test)
    FIGURES       rapor şekilleri
    REPORT_TABLES Tablo 1-5'in Markdown olarak üretilmesi
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import platform
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage import exposure, filters, measure, segmentation  # noqa: E402
from skimage.feature import peak_local_max  # noqa: E402


# ============================================================================
# CONFIG: Projenin tüm sabitleri tek yerde tutulur.
# ============================================================================
#
# Seed kuralı (ödev Bölüm 3): öğrenci numarasının son 5 hanesi + 2026.
# Öğrenci numarası 264329017 -> son 5 hane 29017 -> seed = 29017 + 2026 = 31043.

STUDENT_LAST5 = 29017
SEED = STUDENT_LAST5 + 2026  # = 31043

DATASET_NAME = "Fluo-N2DH-GOWT1"
DATASET_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"

# Proje kök klasörü (bu dosyanın bulunduğu klasör)
PROJECT_ROOT = Path(__file__).resolve().parent

# Veri seti bu klasöre indirilir. Ortam değişkeni ile değiştirilebilir.
DATA_ROOT = Path(os.environ.get("CELL_DATA_ROOT", PROJECT_ROOT / "data"))

# Ek çıktılar ve bütün şekiller tek klasörde: results/
#   results/fig*.png      -> yalnızca grafik (veri seti görüntüsü yok), GitHub'a girer
#   results/img_fig*.png  -> veri seti görüntüsü içerir, .gitignore ile GitHub'a GİRMEZ
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR
REPORT_FIG_DIR = RESULTS_DIR

# Ödevin istediği dosyalar repo kökünde durur
SELECTED_FRAMES_CSV = PROJECT_ROOT / "selected_frames.csv"
EXPERIMENTS_CSV = PROJECT_ROOT / "experiments.csv"
VALIDATION_CSV = PROJECT_ROOT / "validation_results.csv"
FINAL_PIPELINE_JSON = PROJECT_ROOT / "final_pipeline.json"
TEST_LOCKED_CSV = PROJECT_ROOT / "test_predictions_locked.csv"
TEST_RESULTS_CSV = PROJECT_ROOT / "test_results.csv"

# Seçim kuralları (Bölüm 3)
N_DEV = 10
N_VAL = 5
N_TEST_BLOCKS = 3
TEST_BLOCK_LEN = 5
MIN_GAP = 5  # gruplar/bloklar arasında en az 5 karelik boşluk


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# DATA: Veri setinin indirilmesi, görüntülerin ve referans sayıların okunması.
# ============================================================================
#
# Klasör yapısı (Cell Tracking Challenge eğitim arşivi):
#     Fluo-N2DH-GOWT1/
#         01/t000.tif ... t091.tif          -> sekans 01 görüntüleri
#         02/t000.tif ...                   -> sekans 02 görüntüleri
#         01_GT/TRA/man_track000.tif ...    -> sekans 01 takip (tracking) anotasyonları
#         02_GT/TRA/man_track000.tif ...
#         01_GT/SEG/, 02_GT/SEG/            -> yalnızca bazı karelerde piksel maskeleri (kullanmıyoruz)
#
# TRA görüntülerinde her hücre farklı bir pozitif tamsayı (kimlik) ile işaretlidir,
# 0 arka plandır. Bu yüzden bir karedeki referans hücre sayısı =
# sıfır dışındaki farklı etiketlerin sayısıdır (ödev Bölüm 4).

_FRAME_RE = re.compile(r"^t(\d+)\.tif$")


def dataset_dir(root: Path | None = None) -> Path:
    root = Path(root) if root else DATA_ROOT
    return root / DATASET_NAME


def download_dataset(root: Path | None = None) -> Path:
    """Veri seti yoksa resmî bağlantıdan indirir ve açar. Varsa hiçbir şey yapmaz."""
    root = Path(root) if root else DATA_ROOT
    ddir = dataset_dir(root)
    if (ddir / "01").is_dir() and (ddir / "02").is_dir():
        print(f"Veri seti zaten mevcut: {ddir}")
        return ddir
    root.mkdir(parents=True, exist_ok=True)
    zpath = root / f"{DATASET_NAME}.zip"
    if not zpath.exists():
        print(f"İndiriliyor: {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, zpath)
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


# ============================================================================
# SELECTION: Seed ile tekrarlanabilir kare seçimi (ödev Bölüm 3).
# ============================================================================
#
# Kurallar:
#   1. Sekans 01'den rastgele 5 DOĞRULAMA karesi.
#   2. Yine sekans 01'den rastgele 10 GELİŞTİRME karesi; doğrulama kareleriyle
#      çakışmaz ve aralarında en az 5 karelik boşluk vardır.
#   3. Sekans 02'de rastgele 3 başlangıç noktası, her birinden ardışık 5 kare (TEST).
#   4. Test blokları çakışmaz ve aralarında en az 5 karelik boşluk vardır.
#   5. Koşullar sağlanamazsa: aynı seed ile başlatılmış TEK bir rastgele sayı üreteci
#      (numpy default_rng(seed)) ile yeniden çekilir. Üreteç sıfırlanmadığı için
#      her denemedeki çekimler de seed tarafından belirlenir -> deterministik.
#
# "En az 5 karelik boşluk" yorumu: iki kare arasında en az 5 kullanılmayan kare
# bulunur, yani kare numaraları farkı >= MIN_GAP + 1 = 6.

def _min_distance(a, b) -> int:
    return int(min(abs(x - y) for x in a for y in b))


def select_dev_val(frames01: list[int], rng: np.random.Generator, n_dev: int, n_val: int,
                   gap: int, max_attempts: int = 1000):
    frames01 = np.asarray(frames01)
    for attempt in range(1, max_attempts + 1):
        val = np.sort(rng.choice(frames01, size=n_val, replace=False))
        # doğrulama karelerine "gap"ten yakın olmayan kareler geliştirme için uygundur
        eligible = [f for f in frames01 if np.min(np.abs(val - f)) >= gap + 1]
        if len(eligible) < n_dev:
            continue  # koşul sağlanamadı -> aynı üreteçle yeniden çek
        dev = np.sort(rng.choice(eligible, size=n_dev, replace=False))
        return dev.tolist(), val.tolist(), attempt
    raise RuntimeError("Geliştirme/doğrulama seçimi koşulları sağlanamadı")


def select_test_blocks(frames02: list[int], rng: np.random.Generator, n_blocks: int,
                       block_len: int, gap: int, max_attempts: int = 1000):
    frames02 = sorted(frames02)
    fset = set(frames02)
    # bir başlangıç noktası, ardından block_len ardışık kare mevcutsa geçerlidir
    starts = [f for f in frames02 if all((f + k) in fset for k in range(block_len))]
    for attempt in range(1, max_attempts + 1):
        s = np.sort(rng.choice(starts, size=n_blocks, replace=False))
        ok = all(s[i + 1] - (s[i] + block_len - 1) >= gap + 1 for i in range(n_blocks - 1))
        if ok:
            blocks = [[int(x) + k for k in range(block_len)] for x in s]
            return blocks, attempt
    raise RuntimeError("Test bloğu seçimi koşulları sağlanamadı")


def select_frames(frames01: list[int], frames02: list[int], seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Ödevdeki sıra: önce doğrulama, sonra geliştirme, sonra test.
    dev, val, att_dv = select_dev_val(frames01, rng, N_DEV, N_VAL, MIN_GAP)
    blocks, att_t = select_test_blocks(frames02, rng, N_TEST_BLOCKS,
                                       TEST_BLOCK_LEN, MIN_GAP)
    rows = []
    for f in dev:
        rows.append(dict(group="development", sequence="01", frame=f, block="", attempt=att_dv))
    for f in val:
        rows.append(dict(group="validation", sequence="01", frame=f, block="", attempt=att_dv))
    for b, blk in enumerate(blocks, start=1):
        for f in blk:
            rows.append(dict(group="test", sequence="02", frame=f, block=f"B{b}", attempt=att_t))
    df = pd.DataFrame(rows)
    df["seed"] = seed
    return df


def check_selection(df: pd.DataFrame) -> list[str]:
    """Seçimin kuralları sağladığını doğrular; hata listesi döner (boş = sorun yok)."""
    errs = []
    dev = df[df.group == "development"].frame.tolist()
    val = df[df.group == "validation"].frame.tolist()
    if len(dev) != N_DEV or len(val) != N_VAL:
        errs.append("geliştirme/doğrulama sayısı hatalı")
    if set(dev) & set(val):
        errs.append("geliştirme ve doğrulama çakışıyor")
    if dev and val and _min_distance(dev, val) < MIN_GAP + 1:
        errs.append("geliştirme-doğrulama boşluğu < 5 kare")
    test = df[df.group == "test"]
    blocks = [sorted(g.frame.tolist()) for _, g in test.groupby("block")]
    if len(blocks) != N_TEST_BLOCKS:
        errs.append("test blok sayısı hatalı")
    for b in blocks:
        if b != list(range(b[0], b[0] + TEST_BLOCK_LEN)):
            errs.append(f"blok ardışık değil: {b}")
    blocks.sort()
    for a, b in zip(blocks, blocks[1:]):
        if b[0] - a[-1] < MIN_GAP + 1:
            errs.append(f"test blokları arası boşluk < 5: {a} {b}")
    return errs


# ============================================================================
# PREPROCESS: Yoğunluk dönüşümleri (Bölüm 6) ve uzamsal filtreler (Bölüm 7).
# ============================================================================
#
# Bütün fonksiyonlar uint8 (0-255) görüntü alır ve uint8 döndürür. OpenCV'nin
# eşikleme/filtre fonksiyonları en kararlı biçimde uint8 ile çalışır.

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


def minmax_stretch(img: np.ndarray) -> np.ndarray:
    """Ders 2'deki contrast stretching: s = (r - min) / (max - min) * 255."""
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return img.copy()
    return np.round((img.astype(np.float64) - lo) / (hi - lo) * 255).astype(np.uint8)


def sigmoid_stretch(img: np.ndarray, gain: float = 12.0, cutoff: float = 0.5) -> np.ndarray:
    """Ders 2'deki sigmoid kontrast germe: s = 255 / (1 + exp(-gain * (r/255 - cutoff))).
    cutoff'un altındaki yoğunluklar bastırılır, üstündekiler güçlendirilir."""
    r = img.astype(np.float64) / 255.0
    return np.round(255.0 / (1.0 + np.exp(-gain * (r - cutoff)))).astype(np.uint8)


def log_transform(img: np.ndarray) -> np.ndarray:
    """Ders 2'deki log dönüşümü: s = c * log(1 + r), c = 255 / log(256).
    Koyu bölgeleri genişletir (sönük hücreleri parlatır), parlak bölgeleri sıkıştırır."""
    c = 255.0 / np.log(256.0)
    return np.round(c * np.log1p(img.astype(np.float64))).astype(np.uint8)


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
    """Ders 2'deki power-law (gamma) dönüşümü: s = 255 * (r/255)^gamma.
    gamma < 1 koyu bölgeleri aydınlatır, gamma > 1 koyulaştırır."""
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut)


def apply_intensity(img: np.ndarray, cfg: dict, ctx: dict | None = None) -> np.ndarray:
    m = cfg.get("method", "none")
    if m == "none":
        return img
    if m == "stretch":
        return contrast_stretch(img, cfg.get("p_low", 1.0), cfg.get("p_high", 99.5))
    if m == "minmax":
        return minmax_stretch(img)
    if m == "sigmoid":
        return sigmoid_stretch(img, cfg.get("gain", 12.0), cfg.get("cutoff", 0.5))
    if m == "log":
        return log_transform(img)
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
def box_filter(img, ksize: int = 3):
    """Ders 4'teki ortalama (box) filtre: bütün katsayıları 1/(k*k) olan çekirdek."""
    return cv2.blur(img, (int(ksize), int(ksize)))


WEIGHTED_AVG_3x3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16.0


def weighted_average(img):
    """Ders 4'teki ağırlıklı ortalama filtresi: [1 2 1; 2 4 2; 1 2 1] / 16
    (merkeze daha çok ağırlık verir; Gaussian'ın 3x3 yaklaşığı)."""
    return cv2.filter2D(img, -1, WEIGHTED_AVG_3x3)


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


def sharpen_laplacian8(img):
    """Ders 4'teki 8-komşu Laplacian ile keskinleştirme: lap = [1 1 1; 1 -8 1; 1 1 1],
    g = f - lap(f)  (merkez katsayısı negatif olduğu için c = -1)."""
    lap = cv2.filter2D(img.astype(np.float32), -1, np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32))
    return np.clip(img.astype(np.float32) - lap, 0, 255).astype(np.uint8)


def highboost(img, k: float = 3.0):
    """Ders 4'teki unsharp masking / highboost: bulanık = [1 2 1; 2 4 2; 1 2 1]/16 ile
    yumuşatılmış görüntü, maske = f - bulanık, g = f + k * maske.
    k = 1 unsharp masking, k > 1 highboost filtrelemedir."""
    f = img.astype(np.float32)
    blur = cv2.filter2D(f, -1, WEIGHTED_AVG_3x3)
    return np.clip(f + k * (f - blur), 0, 255).astype(np.uint8)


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
    if m == "box":
        return box_filter(img, cfg.get("ksize", 3))
    if m == "weighted_avg":
        return weighted_average(img)
    if m == "gaussian":
        return gaussian(img, cfg.get("ksize", 5), cfg.get("sigma", 0.0))
    if m == "median":
        return median(img, cfg.get("ksize", 5))
    if m == "bilateral":
        return bilateral(img, cfg.get("d", 9), cfg.get("sigma_color", 50), cfg.get("sigma_space", 9))
    if m == "laplacian_sharpen":
        return sharpen_laplacian(img)
    if m == "laplacian8_sharpen":
        return sharpen_laplacian8(img)
    if m == "highboost":
        return highboost(img, cfg.get("k", 3.0))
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


# ============================================================================
# SEGMENT: Segmentasyon yöntemleri (Bölüm 8). Hepsi uint8 görüntü alır ve
# ============================================================================
# bool ikili maske (True = hücre) döndürür. Floresan görüntüde hücreler
# arka plandan PARLAKTIR.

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


# ============================================================================
# MORPH: Morfolojik işlemler ve temas eden hücrelerin ayrılması (Bölüm 9).
# ============================================================================
#
# Temel işlemler (B = yapılandırma elemanı, SE):
#   erosion  : nesneleri küçültür, ince köprüleri koparır, küçük gürültüyü siler
#   dilation : nesneleri büyütür, boşlukları doldurur, yakın nesneleri birleştirebilir
#   opening  : erosion -> dilation. Küçük gürültü ve ince bağlantılar silinir, boyut korunur
#   closing  : dilation -> erosion. Küçük delik/çatlaklar kapanır, boyut korunur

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
    """Bağlı bileşen etiketleme (Ders 3: komşuluk). connectivity=1 -> 4-komşuluk
    (yalnızca yatay/dikey komşular), connectivity=2 -> 8-komşuluk (çaprazlar da bağlı)."""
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


# ============================================================================
# PIPELINE: Konfigürasyon (dict) ile tanımlanan genel hücre sayım pipeline'ı.
# ============================================================================
#
# Bir pipeline şu sırayla çalışır:
#     ham görüntü -> uint8 -> yoğunluk dönüşümü -> filtre(ler) -> segmentasyon
#     -> morfolojik işlemler -> (isteğe bağlı) watershed ile ayırma
#     -> küçük nesne eleme -> etiketleme -> sayım
#
# Örnek konfigürasyon:
#     {
#       "name": "Pipeline A",
#       "intensity":   {"method": "clahe", "clip": 2.0, "tile": 8},
#       "filters":     [{"method": "gaussian", "ksize": 5}],
#       "segmentation": {"method": "otsu"},
#       "morphology":  [{"op": "open", "size": 5}, {"op": "fill_holes"}],
#       "separation":  {"method": "watershed", "min_distance": 15, "smooth_sigma": 2},
#       "min_area": 100
#     }
# Konfigürasyonun JSON olarak saklanabilmesi, final_pipeline.json ile
# pipeline'ın birebir yeniden üretilebilmesini sağlar.

BASELINE_TEMPLATE = {
    "name": "Baseline",
    "intensity": {"method": "none"},
    "filters": [],
    "segmentation": {"method": "otsu"},
    "morphology": [],
    "separation": {"method": "none"},
    "min_area": 0,
    "connectivity": 8,
    "scale": 1.0,
}


def normalize_cfg(cfg: dict) -> dict:
    c = copy.deepcopy(BASELINE_TEMPLATE)
    c.update(copy.deepcopy(cfg))
    if isinstance(c.get("filters"), dict):
        c["filters"] = [c["filters"]]
    return c


def _odd(x: float, lo: int = 1) -> int:
    v = max(lo, int(round(x)))
    return v if v % 2 == 1 else v + 1


def _scale_spatial_params(cfg: dict, scale: float) -> dict:
    """Görüntü ölçeklenince piksel cinsinden bütün boyutlar da ölçeklenir
    (filtre çekirdeği, adaptif blok, yapılandırma elemanı). Böylece yöntem aynı
    fiziksel büyüklükte çalışır; karşılaştırma adil olur."""
    c = copy.deepcopy(cfg)
    for f in c["filters"]:
        if "ksize" in f:
            f["ksize"] = _odd(f["ksize"] * scale, 3)
    if c["segmentation"].get("method") == "adaptive":
        c["segmentation"]["block"] = _odd(c["segmentation"].get("block", 101) * scale, 3)
    for o in c["morphology"]:
        if "size" in o:
            o["size"] = _odd(o["size"] * scale, 1)
    return c


def run_pipeline(raw: np.ndarray, cfg: dict, ctx: dict | None = None, keep_stages: bool = False) -> dict:
    cfg = normalize_cfg(cfg)
    stages = {}
    img = to_uint8(raw)
    scale = float(cfg.get("scale", 1.0))
    if scale != 1.0:
        # Ders 3: geometrik dönüşüm (ölçekleme). Küçültmede INTER_AREA (alan ortalaması)
        # örtüşmeyi (aliasing) azaltır. Alan eşiği ölçeğin karesiyle küçültülür.
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cfg = _scale_spatial_params(cfg, scale)
    if keep_stages:
        stages["0_original"] = img
    img = apply_intensity(img, cfg["intensity"], ctx)
    if keep_stages:
        stages["1_intensity"] = img
    img = apply_filters(img, cfg["filters"])
    if keep_stages:
        stages["2_filter"] = img
    mask = apply_segmentation(img, cfg["segmentation"])
    if keep_stages:
        stages["3_segmentation"] = mask
    mask = apply_morphology(mask, cfg["morphology"])
    if keep_stages:
        stages["4_morphology"] = mask
    sep = cfg["separation"]
    if sep.get("method", "none") == "watershed":
        labels = watershed_split(mask, max(1, int(round(sep.get("min_distance", 15) * scale))),
                                       sep.get("smooth_sigma", 2.0), sep.get("min_peak", 0.0))
    else:
        labels = label_components(mask, connectivity=1 if int(cfg.get("connectivity", 8)) == 4 else 2)
    labels = filter_labels_by_area(labels, int(round(cfg.get("min_area", 0) * scale * scale)))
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
    n += float(c.get("scale", 1.0)) != 1.0
    return int(n)


# ============================================================================
# METRICS: Sayım performans metrikleri (Bölüm 11 ve 13).
# ============================================================================
#
# e_i = tahmin_i - gerçek_i  (işaretli hata)
#   MAE   = ortalama |e_i|                 -> ortalama kaç hücre yanılıyoruz
#   RMSE  = sqrt(ortalama e_i^2)           -> büyük hataları daha çok cezalandırır
#   Bias  = ortalama e_i                   -> >0 fazla sayım (aşırı bölütleme), <0 eksik sayım
#   Exact = (e_i == 0) olan karelerin oranı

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
    ids = np.unique(markers)
    ids = ids[ids > 0]
    n_obj = int(len(np.unique(labels)) - (1 if (labels == 0).any() else 0))
    if len(ids) == 0 or n_obj == 0:
        return {"precision": 0.0, "recall": 0.0, "F1": 0.0}
    cents = ndi.center_of_mass(np.ones_like(markers), markers, ids)
    # Pipeline ölçekleme kullandıysa işaretçi koordinatları etiket görüntüsünün boyutuna ölçeklenir
    sy = labels.shape[0] / markers.shape[0]
    sx = labels.shape[1] / markers.shape[1]
    hit = set()
    for (r, c) in cents:
        rr = min(int(round(r * sy)), labels.shape[0] - 1)
        cc_ = min(int(round(c * sx)), labels.shape[1] - 1)
        v = int(labels[rr, cc_])
        if v > 0:
            hit.add(v)
    tp = len(hit)
    prec, rec = tp / n_obj, tp / len(ids)
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": float(prec), "recall": float(rec), "F1": float(f1)}


# ============================================================================
# EXPERIMENTS: Kontrollü deneyler (Bölüm 6-10) ve aday pipeline üretimi.
# ============================================================================
#
# Yöntem: AŞAMALI (ileri yönlü) kontrollü deney tasarımı.
# Her aşamada YALNIZCA bir faktör değiştirilir; diğer bütün adımlar o ana kadarki
# en iyi konfigürasyonda sabit tutulur. Aşamanın en iyi seçeneği bir sonraki aşamaya
# taşınır. "En iyi" = geçerli olanlar (nesne-işaretçi F1 >= MIN_VALID_F1) arasında
# geliştirme MAE'si en düşük; eşitlikte RMSE, sonra daha basit olan.
#
#   Aşama 0  Baseline: min. alan eşiği ve 4/8-komşuluk (Otsu + bağlı bileşen)
#   Aşama 1  Yoğunluk dönüşümü (orijinal / min-max ve yüzdelik germe / sigmoid / log / gamma /
#                               hist. eşitleme / CLAHE / hist. eşleme)
#   Aşama 2  Yumuşatma-keskinleştirme (yok / box 3,5 / ağırlıklı ort. / Gauss 3,5,9 / median /
#                               bilateral / Laplacian 4,8 / highboost / unsharp)
#   Aşama 3  Segmentasyon                  (sabit / Otsu / üçgen / Li / adaptif / K-means)
#   Aşama 4  Morfoloji (işlem, SE boyutu, sıra)
#   Aşama 5  Temas eden hücreleri ayırma   (yok / watershed farklı min_distance)
#   Aşama 6  Minimum nesne alanı (son ayar)
#   Aşama 7  (isteğe bağlı) Geometrik ölçekleme 1.0 / 0.5
#
# Geliştirme kümesinde seçilen ayarlar doğrulama kümesinde sınanır; test kümesi
# bu modülde HİÇ kullanılmaz.

GLOBAL_SEG = {"fixed", "otsu", "triangle", "li"}


# --------------------------------------------------------------------------
# Veri yükleme
# --------------------------------------------------------------------------
def load_group(ddir, selected: pd.DataFrame, group: str, with_reference: bool = True) -> list[dict]:
    """Bir veri grubunun görüntülerini (ve istenirse referans sayılarını) belleğe alır.
    TEST grubu için with_reference=False kullanılmalıdır (sızıntı önleme)."""
    rows = selected[selected.group == group].sort_values("frame")
    items = []
    for r in rows.itertuples():
        seq = str(r.sequence).zfill(2)
        it = {"sequence": seq, "frame": int(r.frame), "block": r.block,
              "image": load_frame(ddir, seq, int(r.frame))}
        if with_reference:
            it["ref"] = reference_count(ddir, seq, int(r.frame))
            it["markers"] = reference_labels(ddir, seq, int(r.frame))
        items.append(it)
    return items


def choose_match_reference(dev_items: list[dict]) -> dict:
    """Histogram eşleme referansı: geliştirme kümesinde ortalama parlaklığı medyan olan kare.
    (Ödev: referans görüntü yalnızca geliştirme kümesinden seçilmeli.)"""
    means = [to_uint8(it["image"]).mean() for it in dev_items]
    idx = int(np.argsort(means)[len(means) // 2])
    it = dev_items[idx]
    return {"sequence": it["sequence"], "frame": it["frame"]}


def make_ctx(ddir, match_ref: dict | None) -> dict:
    if not match_ref:
        return {}
    raw = load_frame(ddir, match_ref["sequence"], match_ref["frame"])
    return {"match_reference": to_uint8(raw)}


# --------------------------------------------------------------------------
# Değerlendirme
# --------------------------------------------------------------------------
def evaluate(cfg: dict, items: list[dict], ctx: dict) -> dict:
    preds, times, f1s = [], [], []
    for it in items:
        t0 = time.perf_counter()
        out = run_pipeline(it["image"], cfg, ctx)
        times.append(time.perf_counter() - t0)
        preds.append(out["count"])
        if it.get("markers") is not None:
            f1s.append(marker_match(out["labels"], it["markers"])["F1"])
    refs = [it["ref"] for it in items]
    m = count_metrics(preds, refs)
    m["mean_time_s"] = float(np.mean(times))
    m["F1"] = float(np.mean(f1s)) if f1s else float("nan")
    m["preds"] = preds
    m["refs"] = refs
    return m


# Geçerlilik koşulu: sayımı "tesadüfen" doğru olan anlamsız segmentasyonları elemek için
# nesne-işaretçi eşleşme F1'i bu değerin altındaki konfigürasyonlar seçilmez
# (ama tabloya yine yazılır ve tartışılır).
MIN_VALID_F1 = 0.6


def _key(r: dict):
    invalid = not (r.get("F1", 1.0) >= MIN_VALID_F1)
    return (invalid, round(r["MAE"], 6), round(r["RMSE"], 6), complexity(r["cfg"]))


def _better(a: dict, b: dict) -> bool:
    """a, b'den daha iyi mi? Önce geçerlilik (F1 >= MIN_VALID_F1), sonra MAE,
    eşitlikte RMSE, sonra karmaşıklık (daha az adım)."""
    return _key(a) < _key(b)


class ExperimentRunner:
    def __init__(self, dev_items, ctx, verbose=True):
        self.items = dev_items
        self.ctx = ctx
        self.rows = []
        self.per_image = []
        self.results = {}  # exp_id -> dict(cfg, metrics)
        self.verbose = verbose

    def run(self, stage: str, factor: str, cfg: dict) -> dict:
        exp_id = f"E{len(self.rows) + 1:02d}"
        cfg = normalize_cfg(cfg)
        cfg["name"] = exp_id
        m = evaluate(cfg, self.items, self.ctx)
        res = {"id": exp_id, "stage": stage, "factor": factor, "cfg": cfg, **m}
        self.results[exp_id] = res
        self.rows.append({
            "Deney ID": exp_id,
            "Aşama": stage,
            "Değişen faktör": factor,
            "Yoğunluk": describe_intensity(cfg),
            "Filtre": describe_filters(cfg),
            "Segment.": describe_segmentation(cfg),
            "Morfoloji": describe_morphology(cfg),
            "min_area": cfg.get("min_area", 0),
            "Komşuluk": cfg.get("connectivity", 8),
            "Ölçek": cfg.get("scale", 1.0),
            "Dev MAE": round(m["MAE"], 3),
            "Dev RMSE": round(m["RMSE"], 3),
            "Dev Bias": round(m["Bias"], 3),
            "Dev F1 (işaretçi)": round(m["F1"], 3),
            "Ort. süre (s)": round(m["mean_time_s"], 4),
            "Seçildi": "",
            "Param. (JSON)": json.dumps({k: v for k, v in cfg.items() if k != "name"}, ensure_ascii=False),
        })
        for it, p in zip(self.items, m["preds"]):
            self.per_image.append({"Deney ID": exp_id, "frame": it["frame"], "ref": it["ref"], "pred": p})
        if self.verbose:
            print(f"{exp_id} [{stage}] {factor:<38s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} "
                  f"Bias={m['Bias']:+.2f} F1={m['F1']:.2f} t={m['mean_time_s']:.3f}s")
        return res

    def stage(self, stage: str, variants: list[tuple[str, dict]]) -> dict:
        """Bir aşamadaki tüm varyantları çalıştırır, en iyisini işaretleyip döndürür."""
        best = None
        for factor, cfg in variants:
            r = self.run(stage, factor, cfg)
            if best is None or _better(r, best):
                best = r
        for row in self.rows:
            if row["Deney ID"] == best["id"]:
                row["Seçildi"] = "✓"
        if self.verbose:
            print(f"  -> {stage} için seçilen: {best['id']} ({best['factor']})\n")
        return best

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def _with(cfg: dict, **changes) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in changes.items():
        c[k] = copy.deepcopy(v)
    return c


def run_all_experiments(dev_items, ctx, verbose=True):
    """Bütün aşamaları çalıştırır. (runner, baseline_cfg, aday_pipeline_listesi) döndürür."""
    R = ExperimentRunner(dev_items, ctx, verbose)
    base = normalize_cfg(BASELINE_TEMPLATE)

    # Aşama 0: Baseline (Otsu + CCL) için sabit minimum alan eşiği
    s0 = R.stage("0-Baseline min_area",
                 [(f"min_area={a}", _with(base, min_area=a)) for a in (0, 50, 100, 200, 400)])
    # Ders 3: 4- ve 8-komşuluk bağlı bileşen karşılaştırması (baseline'ın son ayarı)
    s0b = R.stage("0-Baseline komşuluk", [
        ("8-komşuluk", _with(s0["cfg"], connectivity=8)),
        ("4-komşuluk", _with(s0["cfg"], connectivity=4)),
    ])
    baseline_cfg = _with(s0b["cfg"], name="Baseline")
    cur = s0b["cfg"]

    # Aşama 1: Yoğunluk dönüşümleri (orijinal mutlaka dahil)
    s1 = R.stage("1-Yoğunluk", [
        ("orijinal (dönüşüm yok)", _with(cur, intensity={"method": "none"})),
        ("contrast stretching min-max", _with(cur, intensity={"method": "minmax"})),
        ("contrast stretching 1-99.5%", _with(cur, intensity={"method": "stretch", "p_low": 1, "p_high": 99.5})),
        ("sigmoid germe gain=12", _with(cur, intensity={"method": "sigmoid", "gain": 12, "cutoff": 0.5})),
        ("log dönüşümü", _with(cur, intensity={"method": "log"})),
        ("gamma=0.5", _with(cur, intensity={"method": "gamma", "gamma": 0.5})),
        ("histogram equalization", _with(cur, intensity={"method": "histeq"})),
        ("CLAHE clip=2 tile=8", _with(cur, intensity={"method": "clahe", "clip": 2.0, "tile": 8})),
        ("CLAHE clip=4 tile=8", _with(cur, intensity={"method": "clahe", "clip": 4.0, "tile": 8})),
        ("histogram matching (dev ref.)", _with(cur, intensity={"method": "match"})),
    ])
    cur = s1["cfg"]

    # Aşama 2: Filtreler (filtresiz mutlaka dahil, Gauss iki farklı kernel)
    s2 = R.stage("2-Filtre", [
        ("filtre yok", _with(cur, filters=[])),
        ("Box (ortalama) 3x3", _with(cur, filters=[{"method": "box", "ksize": 3}])),
        ("Box (ortalama) 5x5", _with(cur, filters=[{"method": "box", "ksize": 5}])),
        ("Ağırlıklı ort. [1 2 1;2 4 2;1 2 1]/16", _with(cur, filters=[{"method": "weighted_avg"}])),
        ("Gaussian 3x3", _with(cur, filters=[{"method": "gaussian", "ksize": 3}])),
        ("Gaussian 5x5", _with(cur, filters=[{"method": "gaussian", "ksize": 5}])),
        ("Gaussian 9x9", _with(cur, filters=[{"method": "gaussian", "ksize": 9}])),
        ("Median 5x5", _with(cur, filters=[{"method": "median", "ksize": 5}])),
        ("Bilateral d=9", _with(cur, filters=[{"method": "bilateral", "d": 9, "sigma_color": 50, "sigma_space": 9}])),
        ("Laplacian (4-komşu) keskinleştirme", _with(cur, filters=[{"method": "laplacian_sharpen"}])),
        ("Laplacian (8-komşu) keskinleştirme", _with(cur, filters=[{"method": "laplacian8_sharpen"}])),
        ("Highboost k=3", _with(cur, filters=[{"method": "highboost", "k": 3.0}])),
        ("Gaussian 5x5 + unsharp", _with(cur, filters=[{"method": "gaussian", "ksize": 5},
                                                       {"method": "unsharp", "ksize": 9, "amount": 1.0}])),
    ])
    cur = s2["cfg"]

    # Aşama 3: Segmentasyon. Sabit eşik değeri, geliştirme görüntülerinin
    # (mevcut ön işlemeden sonraki) Otsu eşiklerinin ortalamasından türetilir.
    ots = []
    for it in dev_items:
        r = run_pipeline(it["image"], cur, ctx, keep_stages=True)["stages"]["2_filter"]
        ots.append(cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    T = int(round(float(np.mean(ots))))
    seg_variants = [
        (f"sabit eşik T={T} (dev Otsu ort.)", {"method": "fixed", "T": T}),
        (f"sabit eşik T={max(T - 10, 1)}", {"method": "fixed", "T": max(T - 10, 1)}),
        ("Otsu", {"method": "otsu"}),
        ("Triangle", {"method": "triangle"}),
        ("Li", {"method": "li"}),
        ("Adaptif Gauss b=151 C=-5", {"method": "adaptive", "block": 151, "C": -5}),
        ("Adaptif Gauss b=151 C=-15", {"method": "adaptive", "block": 151, "C": -15}),
        ("Adaptif Gauss b=301 C=-15", {"method": "adaptive", "block": 301, "C": -15}),
        ("Adaptif b=151 C=-5 ∧ >0.5·Otsu", {"method": "adaptive", "block": 151, "C": -5, "global_floor": 0.5}),
        ("K-means k=2", {"method": "kmeans", "k": 2}),
        ("K-means k=3", {"method": "kmeans", "k": 3}),
    ]
    seg_results = []
    best3 = None
    for factor, seg in seg_variants:
        r = R.run("3-Segmentasyon", factor, _with(cur, segmentation=seg))
        seg_results.append(r)
        if best3 is None or _better(r, best3):
            best3 = r
    for row in R.rows:
        if row["Deney ID"] == best3["id"]:
            row["Seçildi"] = "✓"
    if verbose:
        print(f"  -> 3-Segmentasyon için seçilen: {best3['id']} ({best3['factor']})\n")
    cur = best3["cfg"]

    # Aşama 4: Morfoloji (4 temel işlem, iki SE boyutu, iki farklı sıra)
    s4 = R.stage("4-Morfoloji", [
        ("morfoloji yok", _with(cur, morphology=[])),
        ("erosion 5", _with(cur, morphology=[{"op": "erode", "size": 5}])),
        ("dilation 5", _with(cur, morphology=[{"op": "dilate", "size": 5}])),
        ("opening 3", _with(cur, morphology=[{"op": "open", "size": 3}])),
        ("opening 7", _with(cur, morphology=[{"op": "open", "size": 7}])),
        ("closing 7", _with(cur, morphology=[{"op": "close", "size": 7}])),
        ("opening 7 > closing 7", _with(cur, morphology=[{"op": "open", "size": 7}, {"op": "close", "size": 7}])),
        ("closing 7 > opening 7", _with(cur, morphology=[{"op": "close", "size": 7}, {"op": "open", "size": 7}])),
        ("opening 7 > fill holes", _with(cur, morphology=[{"op": "open", "size": 7}, {"op": "fill_holes"}])),
        ("opening 11 > fill holes", _with(cur, morphology=[{"op": "open", "size": 11}, {"op": "fill_holes"}])),
    ])
    cur = s4["cfg"]

    # Aşama 5: Temas eden hücrelerin ayrılması
    ws_results = []
    s5_best = None
    variants5 = [("ayırma yok (CCL)", _with(cur, separation={"method": "none"}))]
    for md in (7, 11, 15, 21):
        variants5.append((f"watershed min_dist={md} σ=2",
                          _with(cur, separation={"method": "watershed", "min_distance": md, "smooth_sigma": 2.0})))
    for factor, cfg in variants5:
        r = R.run("5-Ayırma", factor, cfg)
        if cfg["separation"]["method"] == "watershed":
            ws_results.append(r)
        if s5_best is None or _better(r, s5_best):
            s5_best = r
    for row in R.rows:
        if row["Deney ID"] == s5_best["id"]:
            row["Seçildi"] = "✓"
    if verbose:
        print(f"  -> 5-Ayırma için seçilen: {s5_best['id']} ({s5_best['factor']})\n")
    cur = s5_best["cfg"]

    # Aşama 6: Minimum alan son ayarı
    s6 = R.stage("6-min_area", [(f"min_area={a}", _with(cur, min_area=a)) for a in (0, 50, 100, 200, 400, 800)])
    cur = s6["cfg"]

    # Aşama 7 (isteğe bağlı, Ders 3): geometrik ölçekleme. Gerekçe: hücreler büyük
    # (onlarca piksel) olduğundan yarım çözünürlükte sayım korunurken süre ~4 kat azalabilir.
    s7 = R.stage("7-Ölçekleme", [
        ("ölçek 1.0 (orijinal çözünürlük)", _with(cur, scale=1.0)),
        ("ölçek 0.5 (INTER_AREA)", _with(cur, scale=0.5)),
    ])
    final_greedy = s7["cfg"]

    # ---------------- Aday pipeline'lar ----------------
    A = _with(final_greedy, name="Pipeline A")
    # B: ayırma adımı tersine çevrilir (A watershed kullanıyorsa CCL, kullanmıyorsa en iyi watershed)
    if A["separation"].get("method") == "watershed":
        B = _with(A, name="Pipeline B", separation={"method": "none"})
        B_note = "A ile aynı, watershed yerine yalnızca bağlı bileşen"
    else:
        best_ws = min(ws_results, key=_key)
        B = _with(A, name="Pipeline B", separation=best_ws["cfg"]["separation"])
        B_note = "A ile aynı + distance transform watershed"
    # C: A'nın segmentasyon ailesinin karşıtı (global <-> yerel/kümeleme) içinden en iyisi
    a_family_global = A["segmentation"]["method"] in GLOBAL_SEG
    pool = [r for r in seg_results if (r["cfg"]["segmentation"]["method"] in GLOBAL_SEG) != a_family_global]
    best_alt = min(pool, key=_key)
    C = _with(A, name="Pipeline C", segmentation=best_alt["cfg"]["segmentation"])
    C_note = f"A ile aynı, segmentasyon: {best_alt['factor']}"
    candidates = [
        {"cfg": A, "note": "Aşamalı deneylerde seçilen en iyi zincir"},
        {"cfg": B, "note": B_note},
        {"cfg": C, "note": C_note},
    ]
    return R, baseline_cfg, candidates


# ============================================================================
# WORKFLOW: Ödevin aşamalarını uçtan uca çalıştıran adımlar.
# ============================================================================
#
#   step1_select_frames      -> selected_frames.csv            (Bölüm 3)
#   step2_references         -> results/reference_counts_devval.csv (Bölüm 4, yalnızca dev+val)
#   step3_experiments        -> experiments.csv, results/candidates.json (Bölüm 5-10)
#   step4_validate_and_freeze-> validation_results.csv, final_pipeline.json (Bölüm 11)
#   step5_predict_test_locked-> test_predictions_locked.csv    (Bölüm 12, referans OKUNMAZ)
#      >>> Bu noktada GitHub'a ayrı commit atılır <<<
#   step6_evaluate_test      -> test_results.csv, results/test_summary.csv, zamansal grafikler (Bölüm 13-14)

def _ddir():
    return dataset_dir()


def _sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _versions() -> dict:
    import scipy
    import skimage
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "scikit-image": skimage.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "matplotlib": matplotlib.__version__}


# ------------------------------------------------------------------ Bölüm 3
def step1_select_frames(overwrite: bool = False) -> pd.DataFrame:
    """Seçim bir kez yapılır; dosya varsa (ve overwrite=False) aynen okunur.
    Böylece algoritma başarısına göre yeniden seçim yapılamaz."""
    if SELECTED_FRAMES_CSV.exists() and not overwrite:
        df = pd.read_csv(SELECTED_FRAMES_CSV, dtype={"sequence": str, "block": str}).fillna("")
        print(f"Mevcut seçim okundu: {SELECTED_FRAMES_CSV.name}")
        return df
    ddir = _ddir()
    f1, f2 = list_frames(ddir, "01"), list_frames(ddir, "02")
    df = select_frames(f1, f2, SEED)
    errs = check_selection(df)
    if errs:
        raise RuntimeError("; ".join(errs))
    df["filename"] = [f"{s}/{image_filename(ddir, s, f)}" for s, f in zip(df.sequence, df.frame)]
    df = df[["group", "sequence", "frame", "filename", "block", "seed", "attempt"]]
    df.to_csv(SELECTED_FRAMES_CSV, index=False)
    print(f"Seed={SEED}; sekans 01: {len(f1)} kare, sekans 02: {len(f2)} kare")
    print(df.groupby("group").frame.apply(list))
    return df


# ------------------------------------------------------------------ Bölüm 4
def step2_references(selected: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca geliştirme + doğrulama referans sayıları (test referansı burada okunmaz)."""
    ddir = _ddir()
    rows = []
    for r in selected[selected.group.isin(["development", "validation"])].itertuples():
        seq = str(r.sequence).zfill(2)
        n = reference_count(ddir, seq, int(r.frame))
        rows.append({"group": r.group, "sequence": seq, "frame": int(r.frame), "ref_count": n,
                     "note": "" if n is not None else "TRA anotasyonu yok"})
    df = pd.DataFrame(rows)
    ensure_dirs()
    df.to_csv(RESULTS_DIR / "reference_counts_devval.csv", index=False)
    return df


# ------------------------------------------------------------------ Bölüm 5-10
def step3_experiments(selected: pd.DataFrame, verbose=True):
    ddir = _ddir()
    dev = load_group(ddir, selected, "development")
    match_ref = choose_match_reference(dev)
    ctx = make_ctx(ddir, match_ref)
    runner, baseline_cfg, candidates = run_all_experiments(dev, ctx, verbose)
    table = runner.table()
    table.to_csv(EXPERIMENTS_CSV, index=False)
    pd.DataFrame(runner.per_image).to_csv(RESULTS_DIR / "experiments_per_image.csv", index=False)
    cand = {"match_reference": match_ref, "baseline": baseline_cfg, "candidates": candidates}
    with open(RESULTS_DIR / "candidates.json", "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)
    return table, cand


# ------------------------------------------------------------------ Bölüm 11
def step4_validate_and_freeze(selected: pd.DataFrame, cand: dict | None = None) -> pd.DataFrame:
    ddir = _ddir()
    if cand is None:
        cand = json.load(open(RESULTS_DIR / "candidates.json", encoding="utf-8"))
    val = load_group(ddir, selected, "validation")
    ctx = make_ctx(ddir, cand["match_reference"])
    rows, per_img = [], []
    entries = [{"cfg": cand["baseline"], "note": "Otsu + bağlı bileşen (sabit)"}] + cand["candidates"]
    for e in entries:
        cfg = e["cfg"]
        m = evaluate(cfg, val, ctx)
        rows.append({"Pipeline": cfg["name"], "Validation MAE": round(m["MAE"], 3),
                     "Validation RMSE": round(m["RMSE"], 3), "Validation Bias": round(m["Bias"], 3),
                     "Validation F1 (işaretçi)": round(m["F1"], 3),
                     "Ortalama süre (s)": round(m["mean_time_s"], 4),
                     "Karmaşıklık (adım)": complexity(cfg), "Açıklama": e["note"],
                     "Seçim": ""})
        for it, p in zip(val, m["preds"]):
            per_img.append({"Pipeline": cfg["name"], "frame": it["frame"], "ref": it["ref"], "pred": p})
    df = pd.DataFrame(rows)
    cands = df[df.Pipeline != "Baseline"].copy()
    # Seçim kuralı: geçerli (F1 >= MIN_VALID_F1) adaylar arasında en düşük MAE;
    # eşitlikte RMSE, sonra süre, sonra karmaşıklık
    cands["_invalid"] = ~(cands["Validation F1 (işaretçi)"] >= MIN_VALID_F1)
    cands = cands.sort_values(["_invalid", "Validation MAE", "Validation RMSE", "Ortalama süre (s)", "Karmaşıklık (adım)"])
    winner = cands.iloc[0].Pipeline
    df.loc[df.Pipeline == winner, "Seçim"] = "✓ Nihai"
    df.to_csv(VALIDATION_CSV, index=False)
    pd.DataFrame(per_img).to_csv(RESULTS_DIR / "validation_per_image.csv", index=False)

    final_cfg = next(e["cfg"] for e in cand["candidates"] if e["cfg"]["name"] == winner)
    final = {
        "seed": SEED,
        "dataset": DATASET_NAME,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "selection_rule": "valid (marker F1 >= %.2f) candidates; min validation MAE; ties: RMSE, mean time, complexity" % MIN_VALID_F1,
        "final_pipeline": final_cfg,
        "baseline": cand["baseline"],
        "match_reference": cand["match_reference"],
        "software_versions": _versions(),
    }
    with open(FINAL_PIPELINE_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"\nNihai pipeline: {winner} -> {FINAL_PIPELINE_JSON.name} kaydedildi")
    return df


# ------------------------------------------------------------------ Bölüm 12
def step5_predict_test_locked(selected: pd.DataFrame) -> pd.DataFrame:
    """Kilitli test tahmini. Bu fonksiyon test referans dosyalarını OKUMAZ
    (load_group(..., with_reference=False))."""
    if TEST_LOCKED_CSV.exists():
        raise RuntimeError(f"{TEST_LOCKED_CSV.name} zaten var. Kilitli tahminler değiştirilemez.")
    ddir = _ddir()
    final = json.load(open(FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = make_ctx(ddir, final["match_reference"])
    test = load_group(ddir, selected, "test", with_reference=False)
    assert all("ref" not in it for it in test)
    rows = []
    for it in test:
        cb, tb = timed_count(it["image"], final["baseline"], ctx)
        cf, tf = timed_count(it["image"], final["final_pipeline"], ctx)
        rows.append({"block": it["block"], "sequence": it["sequence"], "frame": it["frame"],
                     "baseline_pred": cb, "final_pred": cf,
                     "baseline_time_s": round(tb, 4), "final_time_s": round(tf, 4)})
    df = pd.DataFrame(rows)
    df["final_pipeline_sha256"] = _sha256(FINAL_PIPELINE_JSON)
    df.to_csv(TEST_LOCKED_CSV, index=False)
    print(df.to_string(index=False))
    print("\n>>> ŞİMDİ GitHub'a ayrı bir commit at (README'deki 'Kilit commit'i' adımı). <<<")
    return df


# ------------------------------------------------------------------ Bölüm 13-14
def step6_evaluate_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TEST_LOCKED_CSV.exists():
        raise RuntimeError("Önce kilitli test tahminleri üretilmeli (step5).")
    locked = pd.read_csv(TEST_LOCKED_CSV, dtype={"sequence": str})
    h = _sha256(FINAL_PIPELINE_JSON)
    if not (locked.final_pipeline_sha256 == h).all():
        raise RuntimeError("final_pipeline.json kilitten sonra değişmiş! Değerlendirme yapılamaz.")
    ddir = _ddir()
    locked["sequence"] = locked.sequence.str.zfill(2)
    locked["true_count"] = [reference_count(ddir, s, int(f)) for s, f in zip(locked.sequence, locked.frame)]
    locked["baseline_abs_err"] = (locked.baseline_pred - locked.true_count).abs()
    locked["final_abs_err"] = (locked.final_pred - locked.true_count).abs()
    out = locked[["block", "sequence", "frame", "true_count", "baseline_pred", "final_pred",
                  "baseline_abs_err", "final_abs_err", "baseline_time_s", "final_time_s"]]
    out.to_csv(TEST_RESULTS_CSV, index=False)
    summ = []
    for name, col, tcol in (("Baseline", "baseline_pred", "baseline_time_s"),
                            ("Nihai pipeline", "final_pred", "final_time_s")):
        m = count_metrics(out[col], out.true_count)
        summ.append({"Yöntem": name, "MAE": round(m["MAE"], 3), "RMSE": round(m["RMSE"], 3),
                     "Bias": round(m["Bias"], 3), "Exact-count Accuracy": round(m["ExactAcc"], 3),
                     "Ortalama süre (s)": round(out[tcol].mean(), 4)})
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS_DIR / "test_summary.csv", index=False)
    print(out.to_string(index=False))
    print()
    print(summ.to_string(index=False))
    return out, summ


# ------------------------------------------------------------------ Şekiller
def figures_dev(selected: pd.DataFrame):
    """Şekil 1-4 ve deney grafiği. Yalnızca geliştirme/doğrulama verisi kullanılır."""
    ddir = _ddir()
    final = json.load(open(FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = make_ctx(ddir, final["match_reference"])
    dev = load_group(ddir, selected, "development")
    # Temsilî görüntü: referans sayısı medyan olan geliştirme karesi
    it = sorted(dev, key=lambda d: d["ref"])[len(dev) // 2]
    mk = reference_labels(ddir, it["sequence"], it["frame"])
    fig1_flowchart(final["final_pipeline"])
    fig2_intensity(it["image"], ctx, f"(geliştirme karesi {it['frame']})")
    fig_filters(it["image"], final["final_pipeline"], ctx)
    fig3_seg_morph(it["image"], final["final_pipeline"], ctx, mk, it["ref"])
    fig4_stages(it["image"], final["final_pipeline"], ctx, mk, it["ref"])
    # Bölüm 5: baseline segmentasyon çıktısı ve tespit edilen nesneler
    fig4_stages(it["image"], final["baseline"], ctx, mk, it["ref"], fname="fig_baseline_output.png")
    fig_experiments()


def figures_test():
    """Şekil 5-6. Yalnızca kilitli tahminler ve test değerlendirmesinden SONRA çağrılır."""
    ddir = _ddir()
    final = json.load(open(FINAL_PIPELINE_JSON, encoding="utf-8"))
    ctx = make_ctx(ddir, final["match_reference"])
    fig5_temporal()
    fig6_examples(final, ctx)


# ============================================================================
# FIGURES: Rapor şekilleri.
# ============================================================================
#
# Veri seti görüntüsü İÇEREN şekiller  -> report_figures/  (GitHub'a yüklenmez, .gitignore)
# Yalnızca sayı/grafik içeren şekiller -> results/plots/   (GitHub'a yüklenebilir)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"kaydedildi: {path.relative_to(PROJECT_ROOT)}")


def _overlay(ax, img8, labels, markers=None, title=""):
    if markers is not None and markers.shape != labels.shape:
        markers = cv2.resize(markers.astype(np.float32), labels.shape[::-1],
                             interpolation=cv2.INTER_NEAREST).astype(np.int32)
    rgb = segmentation.mark_boundaries(np.dstack([img8] * 3) / 255.0, labels, color=(1, 0.2, 0.2), mode="outer")
    ax.imshow(rgb)
    if markers is not None:
        props = measure.regionprops(markers)
        if props:
            ys, xs = zip(*[p.centroid for p in props])
            ax.plot(xs, ys, "c+", ms=5, mew=1)
    ax.set_title(title)
    ax.axis("off")


# ------------------------------------------------------------------ Bölüm 2
def dataset_overview(ddir=None, n_sample=10):
    """Görüntü boyutu, veri tipi, yoğunluk istatistikleri, histogram.
    Hücre sayısı istatistikleri yalnızca sekans 01 için hesaplanır (sekans 02
    test kaynağıdır; referanslarına önceden bakmamak için)."""
    ddir = ddir or dataset_dir()
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, seq in enumerate(("01", "02")):
        frames = list_frames(ddir, seq)
        sample = frames[:: max(1, len(frames) // n_sample)]
        vals = []
        for f in sample:
            im = load_frame(ddir, seq, f)
            vals.append(im.ravel())
            rows.append({"sequence": seq, "frame": f, "shape": "x".join(map(str, im.shape)),
                         "dtype": str(im.dtype), "min": int(im.min()), "max": int(im.max()),
                         "mean": round(float(im.mean()), 2), "std": round(float(im.std()), 2),
                         "p1": float(np.percentile(im, 1)), "p99": float(np.percentile(im, 99))})
        v = np.concatenate(vals)
        axes[k].hist(v, bins=256, color="0.3", log=True)
        axes[k].set_title(f"Sekans {seq}: {len(frames)} kare, örnek {len(sample)} kare histogramı (log)")
        axes[k].set_xlabel("piksel yoğunluğu")
    _save(fig, PLOTS_DIR / "fig_dataset_histograms.png")
    stats = pd.DataFrame(rows)
    stats.to_csv(RESULTS_DIR / "dataset_overview.csv", index=False)

    # Sekans 01 hücre sayısı zaman serisi + nesne alanı dağılımı (TRA işaretçileri)
    f01 = list_frames(ddir, "01")
    counts = [reference_count(ddir, "01", f) for f in f01]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(f01, counts, "-o", ms=2)
    ax.set_xlabel("kare")
    ax.set_ylabel("referans hücre sayısı")
    ax.set_title("Sekans 01 referans hücre sayısı (TRA)")
    _save(fig, PLOTS_DIR / "fig_seq01_reference_counts.png")

    # Örnek görüntüler (veri seti görüntüsü -> report_figures)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for k, seq in enumerate(("01", "02")):
        im8 = to_uint8(load_frame(ddir, seq, list_frames(ddir, seq)[0]))
        axes[k].imshow(im8, cmap="gray")
        axes[k].set_title(f"Sekans {seq}, ilk kare (uint8'e ölçekli)")
        axes[k].axis("off")
    _save(fig, REPORT_FIG_DIR / "img_fig_dataset_examples.png")
    print(stats.groupby("sequence")[["min", "max", "mean", "std"]].agg(["min", "max"]).round(1).to_string())
    return stats


# ------------------------------------------------------------------ Şekil 1
def fig1_flowchart(final_cfg: dict, path=None):
    c = normalize_cfg(final_cfg)
    steps = [("Girdi", "Ham floresan görüntü\n(TIFF) -> uint8"),
             ("Yoğunluk", describe_intensity(c)),
             ("Filtre", describe_filters(c)),
             ("Segmentasyon", describe_segmentation(c)),
             ("Morfoloji", " > ".join(o["op"] + str(o.get("size", "")) for o in c["morphology"]) or "yok")]
    sep = c["separation"]
    steps.append(("Ayırma", f"distance transform +\nwatershed (min_dist={sep.get('min_distance')})"
                  if sep.get("method") == "watershed" else "bağlı bileşen\netiketleme (8-komşu)"))
    steps.append(("Eleme", f"alan < {c.get('min_area', 0)} px\nnesneleri at"))
    steps.append(("Çıktı", "hücre sayısı\n+ etiket görüntüsü"))
    fig, ax = plt.subplots(figsize=(3.6, 0.95 * len(steps)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for i, (h, t) in enumerate(steps):
        y = len(steps) - i - 0.85
        ax.add_patch(FancyBboxPatch((0.05, y), 0.9, 0.7, boxstyle="round,pad=0.02",
                                    fc="#e8eef7" if 0 < i < len(steps) - 1 else "#d9ead3", ec="0.3"))
        ax.text(0.5, y + 0.35, f"{h}\n{t}", ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            ax.annotate("", (0.5, y - 0.13), (0.5, y), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_title(f"Şekil 1. Nihai pipeline ({final_cfg.get('name', '')})")
    _save(fig, path or PLOTS_DIR / "fig1_final_pipeline_flowchart.png")


# ------------------------------------------------------------------ Şekil 2
def fig2_intensity(raw, ctx, title_suffix=""):
    img = to_uint8(raw)
    variants = [("Orijinal (dönüşüm yok)", img),
                ("Contrast stretching (1-99.5%)", contrast_stretch(img)),
                ("Histogram equalization", hist_equalize(img)),
                ("Sigmoid (gain=12)", sigmoid_stretch(img)),
                ("Log dönüşümü", log_transform(img)),
                ("Gamma = 0.5", gamma_correct(img, 0.5)),
                ("CLAHE (clip=2, tile=8)", clahe(img, 2, 8))]
    if ctx.get("match_reference") is not None:
        variants.append(("Histogram matching (dev ref.)", hist_match(img, ctx["match_reference"])))
    n = len(variants)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4), gridspec_kw={"height_ratios": [3, 1.3]})
    for k, (t, im) in enumerate(variants):
        axes[0, k].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, k].set_title(t, fontsize=8)
        axes[0, k].axis("off")
        axes[1, k].hist(im.ravel(), bins=256, range=(0, 255), color="0.3", log=True)
        axes[1, k].set_xlim(0, 255)
        axes[1, k].set_yticks([])
    fig.suptitle("Şekil 2. Yoğunluk dönüşümleri ve histogramları (log ölçek) " + title_suffix)
    _save(fig, REPORT_FIG_DIR / "img_fig2_intensity_transforms.png")


def fig_filters(raw, cfg, ctx, crop=None):
    """Filtrelerin bir kesit üzerinde karşılaştırması (yakınlaştırılmış)."""
    c = normalize_cfg(cfg)
    img = apply_intensity(to_uint8(raw), c["intensity"], ctx)
    h, w = img.shape
    crop = crop or (slice(h // 3, h // 3 + 256), slice(w // 3, w // 3 + 256))
    variants = [("Filtre yok", img), ("Gaussian 3x3", gaussian(img, 3)),
                ("Gaussian 5x5", gaussian(img, 5)), ("Gaussian 9x9", gaussian(img, 9)),
                ("Box 5x5", box_filter(img, 5)), ("Median 5x5", median(img, 5)),
                ("Laplacian keskinleştirme", sharpen_laplacian(img)), ("Highboost k=3", highboost(img, 3.0))]
    fig, axes = plt.subplots(1, len(variants), figsize=(2.6 * len(variants), 3))
    for ax, (t, im) in zip(axes, variants):
        ax.imshow(im[crop], cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.suptitle("Filtrelerin aynı kesit üzerindeki etkisi")
    _save(fig, REPORT_FIG_DIR / "img_fig_filters_crop.png")


# ------------------------------------------------------------------ Şekil 3
def fig3_seg_morph(raw, cfg, ctx, ref_markers=None, ref_count=None, fixed_T=None):
    c = normalize_cfg(cfg)
    st = run_pipeline(raw, c, ctx, keep_stages=True)["stages"]
    pre = st["2_filter"]
    T = fixed_T if fixed_T is not None else int(cv2.threshold(pre, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    segs = [("Sabit eşik T=%d" % T, fixed_threshold(pre, T)), ("Otsu", otsu(pre)),
            ("Adaptif (b=151, C=-15)", adaptive(pre, 151, -15)), ("K-means (k=2)", kmeans(pre, 2)),
            ("Triangle", triangle(pre)), ("Li", li(pre))]
    base_mask = apply_segmentation(pre, c["segmentation"])
    morphs = [("Morfoloji yok", []), ("Opening 3", [{"op": "open", "size": 3}]),
              ("Opening 11", [{"op": "open", "size": 11}]),
              ("Open 7 > Close 7", [{"op": "open", "size": 7}, {"op": "close", "size": 7}]),
              ("Close 7 > Open 7", [{"op": "close", "size": 7}, {"op": "open", "size": 7}])]
    ncol = max(len(segs), len(morphs) + 1)
    fig, axes = plt.subplots(2, ncol, figsize=(2.9 * ncol, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    ma = c.get("min_area", 0)
    for k, (t, m) in enumerate(segs):
        n = len(np.unique(filter_labels_by_area(label_components(m), ma))) - 1
        axes[0, k].imshow(m, cmap="gray")
        axes[0, k].set_title(f"{t}\nsayım={n}", fontsize=8)
    for k, (t, ops) in enumerate(morphs):
        m = apply_morphology(base_mask, ops)
        lab = filter_labels_by_area(label_components(m), ma)
        axes[1, k].imshow(m, cmap="gray")
        axes[1, k].set_title(f"{c['segmentation']['method']} + {t}\nsayım={len(np.unique(lab)) - 1}", fontsize=8)
    m = apply_morphology(base_mask, c["morphology"])
    lab = filter_labels_by_area(watershed_split(m, 15, 2.0), ma)
    _overlay(axes[1, len(morphs)], st["0_original"], lab, ref_markers,
             f"+ watershed (md=15)\nsayım={len(np.unique(lab)) - 1}")
    sup = "Şekil 3. Segmentasyon (üst) ve morfolojik işlem (alt) çıktıları"
    if ref_count is not None:
        sup += f" — referans sayı = {ref_count}"
    fig.suptitle(sup)
    _save(fig, REPORT_FIG_DIR / "img_fig3_segmentation_morphology.png")


# ------------------------------------------------------------------ Şekil 4
def fig4_stages(raw, cfg, ctx, ref_markers=None, ref_count=None, fname="fig4_final_pipeline_stages.png"):
    out = run_pipeline(raw, cfg, ctx, keep_stages=True)
    st = out["stages"]
    c = normalize_cfg(cfg)
    panels = [("1. Orijinal (uint8)", st["0_original"], "gray"),
              (f"2. Yoğunluk: {describe_intensity(c)}", st["1_intensity"], "gray"),
              (f"3. Filtre: {describe_filters(c)}", st["2_filter"], "gray"),
              (f"4. Segmentasyon: {describe_segmentation(c)}", st["3_segmentation"], "gray"),
              (f"5. Morfoloji: {describe_morphology(c).split('|')[0]}", st["4_morphology"], "gray")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for ax, (t, im, cm) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    title = f"6. Etiketler (sayım={out['count']}"
    title += f", referans={ref_count})" if ref_count is not None else ")"
    _overlay(axes[1, 2], st["0_original"], st["5_labels"], ref_markers, title)
    head = "Şekil 4. Nihai pipeline aşamaları" if cfg.get("name") != "Baseline" else "Baseline (Otsu + bağlı bileşen) çıktısı"
    fig.suptitle(f"{head} ({cfg.get('name', '')}); kırmızı: tespit sınırı, camgöbeği +: referans işaretçi")
    _save(fig, REPORT_FIG_DIR / ("img_" + fname))


# ------------------------------------------------------------------ Deney grafiği
def fig_experiments(exp_csv=None):
    df = pd.read_csv(exp_csv or EXPERIMENTS_CSV)
    stages = list(dict.fromkeys(df["Aşama"]))
    cmap = plt.get_cmap("tab10")
    colors = [cmap(stages.index(s)) for s in df["Aşama"]]
    fig, ax = plt.subplots(figsize=(max(8, 0.32 * len(df)), 3.6))
    ax.bar(df["Deney ID"], df["Dev MAE"], color=colors)
    for i, sel in enumerate(df["Seçildi"].fillna("")):
        if sel:
            ax.text(i, df["Dev MAE"].iloc[i], "★", ha="center", va="bottom")
    ax.set_ylabel("Geliştirme MAE")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Deney ID"], rotation=90)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(stages))]
    ax.legend(handles, stages, fontsize=7, ncol=4, loc="upper right")
    ax.set_title("Kontrollü deneylerin geliştirme MAE değerleri (★ = aşamada seçilen)")
    _save(fig, PLOTS_DIR / "fig_experiments_mae.png")


# ------------------------------------------------------------------ Şekil 5
def fig5_temporal(test_results=None):
    df = pd.read_csv(test_results or TEST_RESULTS_CSV)
    blocks = sorted(df.block.unique())
    fig, axes = plt.subplots(1, len(blocks), figsize=(4.2 * len(blocks), 3.3), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), blocks):
        d = df[df.block == b].sort_values("frame")
        ax.plot(d.frame, d.true_count, "k-o", label="Gerçek (TRA)")
        ax.plot(d.frame, d.baseline_pred, "s--", color="#d95f02", label="Baseline")
        ax.plot(d.frame, d.final_pred, "^-", color="#1b9e77", label="Nihai pipeline")
        ax.set_title(f"Test bloğu {b}: kare {d.frame.min()}–{d.frame.max()}")
        ax.set_xlabel("kare numarası")
        ax.set_xticks(d.frame)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("hücre sayısı")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Şekil 5. Test bloklarında gerçek ve tahmin edilen hücre sayısının zamansal değişimi", y=1.04)
    _save(fig, PLOTS_DIR / "fig5_temporal_counts.png")


# ------------------------------------------------------------------ Şekil 6
def fig6_examples(final: dict, ctx: dict, test_results=None):
    """Başarılı (en küçük hata), hatalı (en büyük hata) ve zorlayıcı (baseline'ın en çok
    yanıldığı) test kareleri; baseline ve nihai pipeline yan yana."""
    ddir = dataset_dir()
    df = pd.read_csv(test_results or TEST_RESULTS_CSV, dtype={"sequence": str})
    df["sequence"] = df.sequence.str.zfill(2)
    picks = [("Başarılı", df.sort_values(["final_abs_err", "frame"]).iloc[0]),
             ("Hatalı", df.sort_values(["final_abs_err", "frame"], ascending=[False, True]).iloc[0]),
             ("Zorlayıcı (baseline'ın en kötüsü)", df.sort_values(["baseline_abs_err", "frame"], ascending=[False, True]).iloc[0])]
    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 4.4 * len(picks)))
    for i, (kind, r) in enumerate(picks):
        raw = load_frame(ddir, r.sequence, int(r.frame))
        mk = reference_labels(ddir, r.sequence, int(r.frame))
        for j, (nm, cfg) in enumerate((("Baseline", final["baseline"]), ("Nihai", final["final_pipeline"]))):
            out = run_pipeline(raw, cfg, ctx, keep_stages=True)
            _overlay(axes[i, j], out["stages"]["0_original"], out["labels"], mk,
                     f"{kind} — kare {int(r.frame)} ({r.block})\n{nm}: tahmin={out['count']}, gerçek={int(r.true_count)}")
    fig.suptitle("Şekil 6. Başarılı, hatalı ve zorlayıcı sayım örnekleri (camgöbeği +: referans hücre)")
    _save(fig, REPORT_FIG_DIR / "img_fig6_success_failure_examples.png")


# ============================================================================
# REPORT_TABLES: Rapordaki zorunlu tabloları (Tablo 1-5) CSV dosyalarından Markdown olarak üretir.
# ============================================================================
# Çıktı: results/report_tables.md  -> rapora kopyalanabilir (Word/Docs'a yapıştırılabilir).

def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def build_report_tables(include_test: bool = True) -> str:
    out = []
    sel = pd.read_csv(SELECTED_FRAMES_CSV, dtype={"sequence": str}).fillna("")
    refs = RESULTS_DIR / "reference_counts_devval.csv"
    if refs.exists():
        r = pd.read_csv(refs, dtype={"sequence": str})[["frame", "group", "ref_count"]]
        sel = sel.merge(r, on=["group", "frame"], how="left")
        sel["ref_count"] = sel["ref_count"].astype("Int64")
    t1 = sel[["group", "sequence", "frame", "filename", "block"] + (["ref_count"] if "ref_count" in sel else [])]
    out.append(f"### Tablo 1. Rastgele seçilen görüntüler ve veri grupları (seed = {SEED})\n\n" + _md(t1))

    exp = pd.read_csv(EXPERIMENTS_CSV).drop(columns=["Param. (JSON)"])
    out.append("### Tablo 2. Kontrollü deneyler (geliştirme kümesi, n=10)\n\n" + _md(exp))

    val = pd.read_csv(VALIDATION_CSV)
    out.append("### Tablo 3. Aday pipeline'ların doğrulama performansı (n=5)\n\n" + _md(val))
    final = json.load(open(FINAL_PIPELINE_JSON, encoding="utf-8"))
    out.append("Nihai pipeline parametreleri:\n\n```json\n" +
               json.dumps(final["final_pipeline"], ensure_ascii=False, indent=2) + "\n```")

    if include_test and TEST_RESULTS_CSV.exists():
        tr = pd.read_csv(TEST_RESULTS_CSV)
        out.append("### Tablo 4. Test kareleri: gerçek ve tahmin edilen hücre sayıları\n\n" + _md(
            tr[["block", "frame", "true_count", "baseline_pred", "final_pred", "baseline_abs_err", "final_abs_err"]]
            .rename(columns={"block": "Blok", "frame": "Kare", "true_count": "Gerçek sayı",
                             "baseline_pred": "Baseline tahmini", "final_pred": "Nihai tahmin",
                             "baseline_abs_err": "Baseline mutlak hata", "final_abs_err": "Nihai mutlak hata"})))
        sm = pd.read_csv(RESULTS_DIR / "test_summary.csv")
        out.append("### Tablo 5. Baseline ve nihai pipeline test performansı (n=15)\n\n" + _md(sm))
    text = "\n\n".join(out) + "\n"
    (RESULTS_DIR / "report_tables.md").write_text(text, encoding="utf-8")
    print(f"kaydedildi: results/report_tables.md")
    return text
