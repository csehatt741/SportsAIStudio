import argparse
import json
import os
import sys
import warnings
from pathlib import Path

from rich import print
from sportsai_model.manifest import ModelType, load_manifest
from sportsai_model.models.person_track_model import PERSON_TRACK_IMAGE_SIZE


def get_model_type(onnx_path: Path) -> ModelType:
  manifest = load_manifest()
  manifest_models = manifest["models"]

  for model_type, model_manifest in manifest_models.items():
    if model_manifest["file"] == onnx_path.name:
      return ModelType(model_type)

  raise RuntimeError(f"Invalid model: {onnx_path.name}")


def build_engine_path(
  onnx_path: Path,
  batch_size: int,
  opt_batch_size: int,
  fp16: bool,
) -> Path:
  batch_suffix = f"b{opt_batch_size}_{batch_size}" if opt_batch_size != batch_size else f"b{opt_batch_size}"
  precision = "fp16" if fp16 else "fp32"
  return onnx_path.with_name(f"{onnx_path.stem}_{batch_suffix}_{precision}.engine")


def create_batch_optimization_profile(
  builder,
  network,
  batch_size: int,
  opt_batch_size: int,
  model_type: ModelType,
):
  """Profile for dynamic batch inputs (1..batch_size, tuned for opt_batch_size), fixing personTrack's HxW."""
  profile = builder.create_optimization_profile()
  has_dynamic_input = False

  for index in range(network.num_inputs):
    model_input = network.get_input(index)

    if all(dim >= 0 for dim in model_input.shape):
      continue

    batch, *rest = model_input.shape

    if model_type == ModelType.PERSON_TRACK and len(rest) == 3:
      channels, height, width = rest
      height, width = PERSON_TRACK_IMAGE_SIZE
      rest = [channels, height, width]

    if any(dim < 0 for dim in rest):
      raise RuntimeError(f"Input {model_input.name!r} has dynamic non-batch dimensions {tuple(model_input.shape)}")

    min_batch = 1 if batch < 0 else batch
    opt_batch = opt_batch_size if batch < 0 else batch
    max_batch = batch_size if batch < 0 else batch

    has_dynamic_input = True
    profile.set_shape(
      model_input.name,
      min=(min_batch, *rest),
      opt=(opt_batch, *rest),
      max=(max_batch, *rest),
    )

  return profile if has_dynamic_input else None


_CONTROL_FLOW_OPS = ("Loop", "If", "Scan")


def _has_control_flow_subgraphs(model) -> bool:
  for node in model.graph.node:
    if node.op_type in _CONTROL_FLOW_OPS:
      return True
    for attr in node.attribute:
      if attr.HasField("g") or len(attr.graphs) > 0:
        return True
  return False


def _convert_onnx_to_fp16_with_subgraphs(model):
  import onnx
  from onnx import helper
  from onnxconverter_common import float16

  blocked: set[str] = set()

  def collect_subgraph_nodes(graph, in_subgraph: bool = False) -> None:
    for node in graph.node:
      if in_subgraph and node.name:
        blocked.add(node.name)
      for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
          if node.name:
            blocked.add(node.name)
          collect_subgraph_nodes(attr.g, True)
        elif attr.type == onnx.AttributeProto.GRAPHS:
          if node.name:
            blocked.add(node.name)
          for sg in attr.graphs:
            collect_subgraph_nodes(sg, True)

  collect_subgraph_nodes(model.graph)

  with warnings.catch_warnings():
    warnings.filterwarnings(
      "ignore",
      message=r"the float32 number .* will be truncated",
      category=UserWarning,
      module=r"onnxconverter_common\.float16",
    )
    converted = float16.convert_float_to_float16(
      model,
      keep_io_types=True,
      op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST) + list(_CONTROL_FLOW_OPS),
      node_block_list=sorted(blocked),
    )

  # Infer outer tensor types to cast any captured outer FP16 tensors back to FP32 inside FP32 subgraphs
  inferred = onnx.shape_inference.infer_shapes(converted, strict_mode=False, check_type=False)
  outer_types: dict[str, int] = {}
  for init in inferred.graph.initializer:
    outer_types[init.name] = init.data_type
  for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
    if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
      outer_types[vi.name] = vi.type.tensor_type.elem_type

  subgraph_counter = 0

  def fix_subgraphs(graph) -> None:
    nonlocal subgraph_counter
    for node in graph.node:
      subgraphs = [attr.g for attr in node.attribute if attr.type == onnx.AttributeProto.GRAPH]
      for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPHS:
          subgraphs.extend(attr.graphs)
      for sg in subgraphs:
        sg_id = subgraph_counter
        subgraph_counter += 1
        defined = (
          {inp.name for inp in sg.input}
          | {init.name for init in sg.initializer}
          | {out for sn in sg.node for out in sn.output}
        )
        cast_map: dict[str, str] = {}
        new_casts = []
        for sn in sg.node:
          for idx, inp in enumerate(sn.input):
            if not inp or inp in defined:
              continue
            if outer_types.get(inp) == onnx.TensorProto.FLOAT16:
              if inp not in cast_map:
                cast_out = f"{inp}__sg{sg_id}_fp32"
                cast_map[inp] = cast_out
                new_casts.append(
                  helper.make_node(
                    "Cast",
                    [inp],
                    [cast_out],
                    name=f"cast_{sg_id}_{len(new_casts)}_fp32",
                    to=onnx.TensorProto.FLOAT,
                  )
                )
              sn.input[idx] = cast_map[inp]
        if new_casts:
          existing = list(sg.node)
          del sg.node[:]
          sg.node.extend(new_casts + existing)
        fix_subgraphs(sg)

  fix_subgraphs(converted.graph)
  return converted


def _convert_onnx_to_fp16(onnx_path: Path) -> bytes:
  import onnx

  model = onnx.load(str(onnx_path))
  if _has_control_flow_subgraphs(model):
    print(
      f"[blue]Converting ONNX model {onnx_path} to FP16 (preserving control-flow subgraphs in FP32)...[/blue]",
      flush=True,
    )
    converted = _convert_onnx_to_fp16_with_subgraphs(model)
    return converted.SerializeToString()

  print(f"[blue]Converting ONNX model {onnx_path} to FP16 via NVIDIA ModelOpt AutoCast...[/blue]", flush=True)
  from modelopt.onnx.autocast import convert_to_mixed_precision

  converted_model = convert_to_mixed_precision(
    onnx_path=str(onnx_path),
    low_precision_type="fp16",
    keep_io_types=True,
    providers=["cpu"],
  )
  return converted_model.SerializeToString()


def export_model_to_tensorrt(
  onnx_path: Path,
  batch_size: int,
  opt_batch_size: int | None = None,
  fp16: bool = False,
  verbose: bool = False,
  output_path: Path | None = None,
) -> Path:
  if batch_size < 1:
    raise ValueError(f"batch_size ({batch_size}) must be at least 1")

  resolved_opt_batch_size = batch_size if opt_batch_size is None else opt_batch_size
  if resolved_opt_batch_size < 1:
    raise ValueError(f"opt_batch_size ({resolved_opt_batch_size}) must be at least 1")
  if resolved_opt_batch_size > batch_size:
    raise ValueError(f"opt_batch_size ({resolved_opt_batch_size}) cannot exceed batch_size ({batch_size})")

  if not onnx_path.is_file():
    raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

  import tensorrt as trt

  log_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
  logger = trt.Logger(log_level)
  builder = trt.Builder(logger)
  network_flags = 0
  if hasattr(trt, "NetworkDefinitionCreationFlag") and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
    network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
  network = builder.create_network(network_flags)
  parser = trt.OnnxParser(network, logger)
  model_type = get_model_type(onnx_path)

  if fp16:
    onnx_bytes = _convert_onnx_to_fp16(onnx_path)
  else:
    onnx_bytes = onnx_path.read_bytes()

  print(f"[blue]Parsing ONNX model {onnx_path}...[/blue]", flush=True)

  parsed = parser.parse(onnx_bytes)

  if not parsed:
    parser_errors = "\n".join(
      str(parser.get_error(index))
      for index in range(parser.num_errors)
    )
    raise RuntimeError(f"Failed to parse ONNX model {onnx_path}:\n{parser_errors}")

  if network.num_outputs == 0:
    raise RuntimeError(f"ONNX model {onnx_path} has no outputs recognized by TensorRT")

  config = builder.create_builder_config()

  profile = create_batch_optimization_profile(builder, network, batch_size, resolved_opt_batch_size, model_type)
  if profile is not None:
    config.add_optimization_profile(profile)

  print("[blue]Building TensorRT engine...[/blue]", flush=True)

  serialized_engine = builder.build_serialized_network(network, config)

  if serialized_engine is None:
    raise RuntimeError("Failed to build TensorRT engine")

  engine_path = output_path or build_engine_path(onnx_path, batch_size, resolved_opt_batch_size, fp16)
  engine_path.parent.mkdir(parents=True, exist_ok=True)
  part_path = engine_path.with_name(f"{engine_path.name}.part")

  try:
    with open(part_path, "wb") as f:
      f.write(serialized_engine)
    os.replace(part_path, engine_path)
  except BaseException:
    if part_path.exists():
      part_path.unlink(missing_ok=True)
    raise

  print(f"[green]TensorRT engine written to {engine_path}[/green]", flush=True)

  return engine_path


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="python -m sportsai_app.inference.tensorrt_export",
    description="Export a SportsAI Studio ONNX model to a TensorRT engine.",
  )
  parser.add_argument("--model", required=True, type=Path, help="Path to the source ONNX model file.")
  parser.add_argument("--batch-size", required=True, type=int, help="Maximum batch size for the TensorRT engine.")
  parser.add_argument(
    "--opt-batch-size",
    type=int,
    default=None,
    help="Optimal batch size for dynamic profiles (defaults to --batch-size).",
  )
  parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision.")
  parser.add_argument("--verbose", action="store_true", help="Enable verbose TensorRT builder logging.")
  parser.add_argument("--output", type=Path, default=None, help="Optional output path for the .engine file.")
  parser.add_argument(
    "--json-result",
    action="store_true",
    help="Emit a machine-readable JSON result line upon completion.",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)

  opt_batch_size = args.opt_batch_size if args.opt_batch_size is not None else args.batch_size
  if args.batch_size < 1:
    parser.error(f"--batch-size ({args.batch_size}) must be at least 1")
  if opt_batch_size < 1:
    parser.error(f"--opt-batch-size ({opt_batch_size}) must be at least 1")
  if opt_batch_size > args.batch_size:
    parser.error(f"--opt-batch-size ({opt_batch_size}) cannot exceed --batch-size ({args.batch_size})")

  engine_path = export_model_to_tensorrt(
    onnx_path=args.model,
    batch_size=args.batch_size,
    opt_batch_size=opt_batch_size,
    fp16=args.fp16,
    verbose=args.verbose,
    output_path=args.output,
  )

  if args.json_result:
    import tensorrt as trt

    payload = {
      "engine_path": str(engine_path),
      "engine_file": engine_path.name,
      "size": engine_path.stat().st_size,
      "batch_size": args.batch_size,
      "opt_batch_size": opt_batch_size,
      "fp16": bool(args.fp16),
      "tensorrt_version": getattr(trt, "__version__", None),
    }
    sys.stdout.write(f"TENSORRT_EXPORT_RESULT={json.dumps(payload)}\n")
    sys.stdout.flush()

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
