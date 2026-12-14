from pathlib import Path

from sportsai_model.manifest import ModelType, load_manifest

type HeadThresholds = list[float] | float
type ModelThresholds = dict[ModelType, dict[str, HeadThresholds]]

def resolve_models(model_paths: dict[ModelType, Path | None]) -> ModelThresholds:
  manifest = load_manifest()
  manifest_models = dict(manifest["models"])

  model_thresholds: ModelThresholds = {}
  errors: list[str] = []

  for model_type, model_path in model_paths.items():
    if model_path is None:
      errors.append(f"Model path for {model_type} is not configured")
    elif not model_path.is_file():
      errors.append(f"Model for {model_type} not found: {model_path}")

    model_manifest = manifest_models[model_type.value]
    manifest_thresholds = model_manifest.get("thresholds")
    if manifest_thresholds is not None:
      model_thresholds[model_type] = manifest_thresholds

  if errors:
    raise RuntimeError(
      "Model setup failed (ensure models are downloaded via 'sportsai-models ensure' or the SportsAI Studio Launcher):\n"
      + "\n".join(f"  - {error}" for error in errors)
    )

  return model_thresholds
