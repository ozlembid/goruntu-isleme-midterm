"""Projenin tüm sabitleri tek yerde tutulur.

Seed kuralı (ödev Bölüm 3): öğrenci numarasının son 5 hanesi + 2026.
Öğrenci numarası 264329017 -> son 5 hane 29017 -> seed = 29017 + 2026 = 31043.
"""
from pathlib import Path
import os

STUDENT_LAST5 = 29017
SEED = STUDENT_LAST5 + 2026  # = 31043

DATASET_NAME = "Fluo-N2DH-GOWT1"
DATASET_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"

# Proje kök klasörü (bu dosyanın bir üstü)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Veri seti bu klasöre indirilir. Ortam değişkeni ile değiştirilebilir.
DATA_ROOT = Path(os.environ.get("CELL_DATA_ROOT", PROJECT_ROOT / "data"))

# Çıktı klasörleri
RESULTS_DIR = PROJECT_ROOT / "results"          # CSV/JSON dışındaki sayısal çıktılar, grafikler (GitHub'a girer)
PLOTS_DIR = RESULTS_DIR / "plots"               # veri seti görüntüsü İÇERMEYEN grafikler
REPORT_FIG_DIR = PROJECT_ROOT / "report_figures"  # veri seti görüntüsü içeren şekiller (GitHub'a GİRMEZ)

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
    for d in (RESULTS_DIR, PLOTS_DIR, REPORT_FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
