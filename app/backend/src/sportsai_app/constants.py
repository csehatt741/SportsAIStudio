from pathlib import Path

from dotenv import load_dotenv
from sportsai_app.common import optional_env_path

load_dotenv()

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
MODELS_FOLDER = optional_env_path("MODEL_PATH", PROJECT_ROOT / "models").resolve()
STATIC_FOLDER = optional_env_path("FRONTEND_DIST_PATH", PACKAGE_ROOT / "static").resolve()