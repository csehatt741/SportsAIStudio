import os
from pathlib import Path

def optional_env_path(name: str, parent: Path | None = None, default: Path | None = None) -> Path:
  value = os.getenv(name)

  if value and value.strip():
    return parent / value.strip() if parent is not None else Path(value.strip())

  return default