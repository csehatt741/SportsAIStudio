import numpy as np
import tensorrt as trt
import torch

from collections import defaultdict
from pathlib import Path

from sportsai_app.inference.inference_model import InferenceModel

class TensorRTInferenceModel(InferenceModel):
  def __init__(self, model: Path):
      logger, runtime, engine, context = self.create_context(model)
      input_names, output_names = self.get_io_names(engine)

      self.logger = logger
      self.runtime = runtime
      self.engine = engine
      self.context = context
      self.input_names = input_names
      self.output_names = output_names
      self.stream = torch.cuda.Stream()

  def predict(self, features: dict[str, np.ndarray], batch_size: int, verbose: int):
    input_tensors: dict[str, list[torch.tensor]] = defaultdict(list)
    preds: dict[str, list[torch.Tensor]] = defaultdict(list)

    total = len(next(iter(features.values())))

    with torch.cuda.stream(self.stream):
      for i in range(0, total, batch_size):
        batch_actual_size = min(batch_size, total - i)
        padding = batch_size - batch_actual_size

        for input_name in self.input_names:
          batch_features = features[input_name][i:i + batch_size]

          if padding > 0:
            batch_features = np.pad(
              batch_features,
              [(0, padding)] + [(0, 0)] * (batch_features.ndim - 1),
              mode="constant",
            )

          input_tensor = (
            torch.from_numpy(np.ascontiguousarray(batch_features))
            .cuda()
            .contiguous()
          )

          self.context.set_input_shape(
            input_name,
            tuple(input_tensor.shape),
          )

          self.context.set_tensor_address(
            input_name,
            input_tensor.data_ptr(),
          )

          input_tensors[input_name].append(input_tensor)

        batch_outputs = {}

        for output_name in self.output_names:
          output_shape = tuple(
            self.context.get_tensor_shape(output_name)
          )

          trt_dtype = self.engine.get_tensor_dtype(output_name)
          numpy_dtype = np.dtype(trt.nptype(trt_dtype))
          torch_dtype = torch.from_numpy(np.empty((), dtype=numpy_dtype)).dtype

          output_tensor = torch.empty(
            output_shape,
            dtype=torch_dtype,
            device="cuda",
          )

          self.context.set_tensor_address(
            output_name,
            output_tensor.data_ptr(),
          )

          batch_outputs[output_name] = output_tensor

        self.context.execute_async_v3(self.stream.cuda_stream)

        for output_name, output_tensor in batch_outputs.items():
          preds[output_name].append(output_tensor[:batch_actual_size].clone())

    self.stream.synchronize()

    return {
      output_name: torch.cat(outputs, dim=0).cpu().numpy()
      for output_name, outputs in preds.items()
    }

  def close(self) -> None:
    if self.stream is not None:
      self.stream.synchronize()

    self.context = None
    self.engine = None
    self.runtime = None
    self.logger = None
    self.stream = None

  @staticmethod
  def create_context(model: Path):
    logger = trt.Logger(trt.Logger.WARNING)

    with open(model, "rb") as f:
      engine_data = f.read()

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_data)

    if engine is None:
      raise RuntimeError("Failed to load TensorRT engine")

    context = engine.create_execution_context()

    return logger, runtime, engine, context

  @staticmethod
  def get_io_names(engine):
    input_names = []
    output_names = []

    for i in range(engine.num_io_tensors):
      name = engine.get_tensor_name(i)
      mode = engine.get_tensor_mode(name)

      if(mode.name == "INPUT"):
        input_names.append(name)
      else:
        output_names.append(name)

    return input_names, output_names
