"""Shared settings for the whole project.

Edit CLASSES if the list of banknotes in circulation is different
(check the Central Bank of Uzbekistan website).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"              # photos exactly as taken (not in Git)
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned + resized (not in Git)
METADATA_CSV = ROOT / "data" / "metadata.csv"
SPLITS_DIR = ROOT / "data" / "splits"
EXAMPLES_DIR = ROOT / "data" / "examples"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_CSV = ROOT / "experiments.csv"

# Order matters: index in this list = class id used by every model.
# Checked Nov 2026 (cbu.uz, cash circulation review Feb 2026):
#  - 200 000 and 100 000 are the most common notes;
#  - 5 000, 10 000, 50 000, 100 000 exist in an OLD and a NEW design; the old
#    series is being withdrawn gradually -> photograph both, label by
#    denomination, record the design in metadata.csv ("old"/"new");
#  - 1 000 and 2 000 notes are rare (1 000 also exists as a coin). If you
#    cannot find enough of them, remove them from this list.
CLASSES = [
    "1000", "2000", "5000", "10000", "20000",
    "50000", "100000", "200000", "not_banknote",
]
NEGATIVE_CLASS = "not_banknote"

IMG_SIZE = 128   # every image becomes IMG_SIZE x IMG_SIZE after letterboxing
SEED = 42

# Per-channel mean/std used to normalise images for the CNN.
# Recompute on your train split with `python -m src.stats` and paste here.
MEAN = (0.5, 0.5, 0.5)
STD = (0.25, 0.25, 0.25)
