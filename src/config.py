"""Paths, file list and seeds shared by all notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The dataset is not in the repository. Put MachineLearningCSV.zip and
# MachineLearningCSV.md5 into data/ or point DLC_DATA_DIR to another folder.
DATA_DIR = Path(os.environ.get("DLC_DATA_DIR", ROOT / "data"))
RAW_ZIP = DATA_DIR / "MachineLearningCSV.zip"
RAW_MD5 = DATA_DIR / "MachineLearningCSV.md5"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"
MANIFEST_DIR = ROOT / "manifests"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, TABLE_DIR, FIG_DIR, MODEL_DIR, MANIFEST_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42                  # splits, subsamples, scikit-learn models
MLP_SEEDS = [42, 43, 44]   # final MLP configuration is trained with each of these

# One CSV per capture session, in time order. The short name goes into the `day` column.
FILES = [
    ("Monday-WorkingHours.pcap_ISCX.csv", "Mon"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", "Tue"),
    ("Wednesday-workingHours.pcap_ISCX.csv", "Wed"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", "Thu-AM"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Thu-PM"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", "Fri-AM"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Fri-PM-PortScan"),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "Fri-PM-DDoS"),
]
DAYS = [d for _, d in FILES]

LABEL = "Label"
META = ["Label", "day", "row_in_file"]   # columns that are not features
PORT = "Destination Port"
