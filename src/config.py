"""Central configuration for the XAI-NIDS project.

All paths and constants live here so that other modules never hard-code them.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# This file is at <project_root>/src/config.py, so parents[1] is <project_root>.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

TRAIN_FILE = RAW_DATA_DIR / "train.csv"
TEST_FILE = RAW_DATA_DIR / "test.csv"

# ---------------------------------------------------------------------------
# Dataset settings: NSL-KDD
# ---------------------------------------------------------------------------
# The original NSL-KDD files (KDDTrain+ / KDDTest+) have NO header row,
# so we supply the column names ourselves.
HAS_HEADER = False

FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"  # extra column in NSL-KDD, dropped later

# Full list of 43 columns in file order
COLUMN_NAMES = FEATURE_COLUMNS + [LABEL_COLUMN, DIFFICULTY_COLUMN]

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

# In NSL-KDD the normal class is literally called "normal"
NORMAL_LABEL = "normal"

# ---------------------------------------------------------------------------
# General settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_directories() -> None:
    """Create all output folders if they do not already exist."""
    for folder in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)