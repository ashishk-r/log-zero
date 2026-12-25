import os
from pathlib import Path

# Resolve project root: logzero/
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = Path(os.getenv("LOGZERO_DB_PATH", str(DATABASE_DIR / "logzero.db")))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATABASE_PATH}")

ML_MODELS_DIR = PROJECT_ROOT / "ml_models"
SAVED_MODELS_DIR = ML_MODELS_DIR / "saved_models"
DATASETS_DIR = ML_MODELS_DIR / "datasets"
REPORTS_DIR = ML_MODELS_DIR / "reports"

for directory in (SAVED_MODELS_DIR, DATASETS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Existing models
ISOLATION_FOREST_PATH = SAVED_MODELS_DIR / "isolation_forest.joblib"
XGBOOST_MODEL_PATH = SAVED_MODELS_DIR / "xgboost_classifier.json"

# New PyTorch models
AUTOENCODER_MODEL_PATH = SAVED_MODELS_DIR / "autoencoder.pt"
AUTOENCODER_META_PATH = SAVED_MODELS_DIR / "autoencoder_meta.json"

BILSTM_GRU_MODEL_PATH = SAVED_MODELS_DIR / "bilstm_gru.pt"
BILSTM_GRU_META_PATH = SAVED_MODELS_DIR / "bilstm_gru_meta.json"

TRANSFORMER_MODEL_PATH = SAVED_MODELS_DIR / "transformer_encoder.pt"
TRANSFORMER_META_PATH = SAVED_MODELS_DIR / "transformer_encoder_meta.json"

GNN_MODEL_PATH = SAVED_MODELS_DIR / "gnn_gat.pt"
GNN_META_PATH = SAVED_MODELS_DIR / "gnn_gat_meta.json"

MODEL_METADATA_PATH = SAVED_MODELS_DIR / "model_metadata.json"
DEFAULT_DATASET_PATH = DATASETS_DIR / "logzero_synthetic_dataset.csv"
EVALUATION_REPORT_JSON = REPORTS_DIR / "evaluation_report.json"
EVALUATION_REPORT_MD = REPORTS_DIR / "evaluation_report.md"

APP_NAME = "LogZero Security Operations Platform"
APP_VERSION = "3.0.0"

# Dynamic Model Switching configuration
FAST_PATH_SCORE_THRESHOLD = float(os.getenv("LOGZERO_DEEP_THRESHOLD", "30.0"))
SEQUENCE_LENGTH = int(os.getenv("LOGZERO_SEQUENCE_LENGTH", "10"))
GNN_WINDOW_MINUTES = int(os.getenv("LOGZERO_GNN_WINDOW_MINUTES", "10"))
GNN_MAX_EVENTS = int(os.getenv("LOGZERO_GNN_MAX_EVENTS", "80"))

# Configurable Threat Score Blending Weights (automatically normalized over active models)
THREAT_WEIGHTS_FAST = {
    "xgboost": 0.45,
    "isolation_forest": 0.25,
    "autoencoder": 0.30,
}

THREAT_WEIGHTS_DEEP = {
    "xgboost": 0.26,
    "isolation_forest": 0.12,
    "autoencoder": 0.14,
    "bilstm_gru": 0.18,
    "transformer": 0.16,
    "gnn": 0.14,
}

# Fallback weights if only the original two models are trained
THREAT_WEIGHTS_LEGACY = {
    "xgboost": 0.65,
    "isolation_forest": 0.35,
}

# Optional API token for sensitive export endpoints (disabled if unset for local dev)
ADMIN_EXPORT_TOKEN = os.getenv("LOGZERO_ADMIN_TOKEN", "")
