"""Seed ile tekrarlanabilir kare seçimi (ödev Bölüm 3).

Kurallar:
  1. Sekans 01'den rastgele 5 DOĞRULAMA karesi.
  2. Yine sekans 01'den rastgele 10 GELİŞTİRME karesi; doğrulama kareleriyle
     çakışmaz ve aralarında en az 5 karelik boşluk vardır.
  3. Sekans 02'de rastgele 3 başlangıç noktası, her birinden ardışık 5 kare (TEST).
  4. Test blokları çakışmaz ve aralarında en az 5 karelik boşluk vardır.
  5. Koşullar sağlanamazsa: aynı seed ile başlatılmış TEK bir rastgele sayı üreteci
     (numpy default_rng(seed)) ile yeniden çekilir. Üreteç sıfırlanmadığı için
     her denemedeki çekimler de seed tarafından belirlenir -> deterministik.

"En az 5 karelik boşluk" yorumu: iki kare arasında en az 5 kullanılmayan kare
bulunur, yani kare numaraları farkı >= MIN_GAP + 1 = 6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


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


def select_frames(frames01: list[int], frames02: list[int], seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Ödevdeki sıra: önce doğrulama, sonra geliştirme, sonra test.
    dev, val, att_dv = select_dev_val(frames01, rng, config.N_DEV, config.N_VAL, config.MIN_GAP)
    blocks, att_t = select_test_blocks(frames02, rng, config.N_TEST_BLOCKS,
                                       config.TEST_BLOCK_LEN, config.MIN_GAP)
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
    if len(dev) != config.N_DEV or len(val) != config.N_VAL:
        errs.append("geliştirme/doğrulama sayısı hatalı")
    if set(dev) & set(val):
        errs.append("geliştirme ve doğrulama çakışıyor")
    if dev and val and _min_distance(dev, val) < config.MIN_GAP + 1:
        errs.append("geliştirme-doğrulama boşluğu < 5 kare")
    test = df[df.group == "test"]
    blocks = [sorted(g.frame.tolist()) for _, g in test.groupby("block")]
    if len(blocks) != config.N_TEST_BLOCKS:
        errs.append("test blok sayısı hatalı")
    for b in blocks:
        if b != list(range(b[0], b[0] + config.TEST_BLOCK_LEN)):
            errs.append(f"blok ardışık değil: {b}")
    blocks.sort()
    for a, b in zip(blocks, blocks[1:]):
        if b[0] - a[-1] < config.MIN_GAP + 1:
            errs.append(f"test blokları arası boşluk < 5: {a} {b}")
    return errs
