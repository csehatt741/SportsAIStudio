import tensorrt as trt

from pathlib import Path
from rich import print

from sportsai_core.manifest import load_manifest
from sportsai_core.models.person_track_model import PERSON_TRACK_IMAGE_SIZE
from sportsai_core.shared_types import ModelType

def export_model_to_tensorrt(onnx_path: Path, batch_size: int, opt_batch_size: int, fp16: bool, verbose: bool):
  log_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
  logger = trt.Logger(log_level)
  builder = trt.Builder(logger)
  network = builder.create_network()
  parser = trt.OnnxParser(network, logger)
  model_type = get_model_type(onnx_path)

  print(f"[blue]Parsing ONNX model {onnx_path}...[/blue]")

  with open(onnx_path, "rb") as model:
    parsed = parser.parse(model.read())

  if not parsed:
    parser_errors = "\n".join(
      str(parser.get_error(index))
      for index in range(parser.num_errors)
    )
    raise RuntimeError(f"Failed to parse ONNX model {onnx_path}:\n{parser_errors}")

  if network.num_outputs == 0:
    raise RuntimeError(f"ONNX model {onnx_path} has no outputs recognized by TensorRT")

  config = builder.create_builder_config()

  if fp16:
    config.set_flag(trt.BuilderFlag.FP16)

  profile = create_batch_optimization_profile(builder, network, batch_size, opt_batch_size, model_type)
  if profile is not None:
    config.add_optimization_profile(profile)

  print("[blue]Building TensorRT engine...[/blue]")

  serialized_engine = builder.build_serialized_network(network, config)

  if serialized_engine is None:
    raise RuntimeError("Failed to build TensorRT engine")

  batch_size = f"b{opt_batch_size}_{batch_size}" if opt_batch_size != batch_size else f"b{opt_batch_size}"
  precision = "fp16" if fp16 else "fp32"
  engine_path = onnx_path.with_name(f"{onnx_path.stem}_{batch_size}_{precision}.engine")

  with open(engine_path, "wb") as f:
    f.write(serialized_engine)

  print(f"[green]TensorRT engine written to {engine_path}[/green]")

  return engine_path

def get_model_type(onnx_path: Path) -> ModelType:
  manifest = load_manifest()
  manifest_models = manifest["models"]

  for model_type, model_manifest in manifest_models.items():
    if model_manifest["file"] == onnx_path.name:
      return ModelType(model_type)

  raise RuntimeError(f"Invalid model: {onnx_path.name}")

def create_batch_optimization_profile(
  builder: trt.Builder,
  network: trt.INetworkDefinition,
  batch_size: int,
  opt_batch_size: int,
  model_type: ModelType,
) -> trt.IOptimizationProfile | None:
  """Profile for dynamic batch inputs (1..batch_size, tuned for opt_batch_size), fixing personTrack's HxW."""
  profile = builder.create_optimization_profile()
  has_dynamic_input = False

  for index in range(network.num_inputs):
    input = network.get_input(index)

    if all(dim >= 0 for dim in input.shape):
      continue

    batch, *rest = input.shape

    if model_type == ModelType.PERSON_TRACK and len(rest) == 3:
      channels, height, width = rest
      height, width = PERSON_TRACK_IMAGE_SIZE
      rest = [channels, height, width]

    if any(dim < 0 for dim in rest):
      raise RuntimeError(f"Input {input.name!r} has dynamic non-batch dimensions {tuple(input.shape)}")

    min_batch = 1 if batch < 0 else batch
    opt_batch = opt_batch_size if batch < 0 else batch
    max_batch = batch_size if batch < 0 else batch

    has_dynamic_input = True
    profile.set_shape(
      input.name,
      min=(min_batch, *rest),
      opt=(opt_batch, *rest),
      max=(max_batch, *rest),
    )

  return profile if has_dynamic_input else None
