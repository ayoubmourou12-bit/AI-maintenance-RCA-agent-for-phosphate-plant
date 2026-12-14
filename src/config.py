from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CONFIG_DIR = PROJECT_ROOT / os.getenv("CONFIG_DIR", "config")
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
ARTIFACTS_DIR = PROJECT_ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")

MODELS_DIR = ARTIFACTS_DIR / "models"
ENCODERS_DIR = ARTIFACTS_DIR / "encoders"
RAG_DIR = ARTIFACTS_DIR / "rag"
METADATA_DIR = ARTIFACTS_DIR / "metadata"
FEEDBACK_DIR = ARTIFACTS_DIR / "feedback"

# Legacy fallback directory (prior to running notebooks/maintenance_pipeline.ipynb)
LEGACY_MODELS_DIR = PROJECT_ROOT / "notebooks" / "models"

TAXONOMY_PATH = CONFIG_DIR / "taxonomy.json"
FEEDBACK_FILE = FEEDBACK_DIR / "feedback_log.jsonl"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "df_ml.parquet"

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-base"
)
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Default inference thresholds (overridden by artifacts/metadata/model_metadata.json when present)
DEFAULT_FAMILY_MARGIN = 0.15
DEFAULT_FAMILY_BOOST_CLASS = "Instrumentation"
DEFAULT_FAMILY_BASE_CLASS = "Process / Material"
DEFAULT_SEVERITY_HIGH_THRESHOLD = 0.20
DEFAULT_RAG_MIN_SIMILARITY = 0.50
DEFAULT_RAG_MIN_AGREEMENT = 2
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.40
N_EMBED = 768
