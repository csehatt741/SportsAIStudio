import os
from pathlib import Path

def optional_env_path(name: str, default: Path | None = None) -> Path:
  value = os.getenv(name)

  if value and value.strip():
    return Path(value.strip())

  return default