from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_PATH = PACKAGE_ROOT.parents[1]
MODELS_FOLDER = PROJECT_PATH / "models"