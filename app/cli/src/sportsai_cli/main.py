import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import argparse

from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

from sportsai_cli.export_model import export_model_to_tensorrt

class Command(Enum):
  EXPORT_MODEL_TENSORRT = "export_model_tensorrt"

class Param(StrEnum):
  MODEL = "model"
  BATCH_SIZE = "batch_size"
  OPT_BATCH_SIZE = "opt_batch_size"
  FP16 = "fp16"
  VERBOSE = "verbose"

def require_param(args: argparse.Namespace, param: Param):
  value = getattr(args, param)
  if value is None:
    print(f"Parameter '{param}' is mandatory")
    raise SystemExit(1)
  return value

def optional_param(args: argparse.Namespace, param: Param, default_value: Any = None):
  value = getattr(args, param)
  if value is None:
    return default_value
  return value

def handle_export_model_to_tensorrt(args: argparse.Namespace):
  onnx_path = Path(require_param(args, Param.MODEL))
  batch_size = require_param(args, Param.BATCH_SIZE)
  opt_batch_size = optional_param(args, Param.OPT_BATCH_SIZE)
  fp16 = optional_param(args, Param.FP16, False)
  verbose = optional_param(args, Param.VERBOSE, False)

  opt_batch_size = opt_batch_size or batch_size

  if opt_batch_size > batch_size:
    raise SystemExit(f"--{Param.OPT_BATCH_SIZE} ({opt_batch_size}) cannot exceed --{Param.BATCH_SIZE} ({batch_size})")

  export_model_to_tensorrt(
    onnx_path=onnx_path,
    batch_size=batch_size,
    opt_batch_size=opt_batch_size,
    fp16=fp16,
    verbose=verbose,
  )

HANDLERS = {
  Command.EXPORT_MODEL_TENSORRT: handle_export_model_to_tensorrt,
}

def build_parser():
  parser = argparse.ArgumentParser()

  parser.add_argument("func", type=Command)

  parser.add_argument(f"--{Param.MODEL}")
  parser.add_argument(f"--{Param.BATCH_SIZE}", type=int)
  parser.add_argument(f"--{Param.OPT_BATCH_SIZE}", type=int)
  parser.add_argument(f"--{Param.FP16}", action="store_true")
  parser.add_argument(f"--{Param.VERBOSE}", action="store_true")

  return parser

def main():
  parser = build_parser()
  args = parser.parse_args()

  handler = HANDLERS.get(args.func)

  if not handler:
    print(f"Unknown command: {args.func}")
    raise SystemExit(1)

  handler(args)

if __name__ == "__main__":
  main()
