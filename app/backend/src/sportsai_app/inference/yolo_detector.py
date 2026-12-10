from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch


LETTERBOX_COLOR = 114


def _compute_letterbox_params(orig_h: int, orig_w: int, input_h: int, input_w: int) -> tuple[float, int, int, int, int]:
  """Compute Ultralytics-compatible letterbox resize & padding parameters."""
  gain = min(input_h / orig_h, input_w / orig_w)
  new_w = int(round(orig_w * gain))
  new_h = int(round(orig_h * gain))
  pad_w = (input_w - new_w) / 2.0
  pad_h = (input_h - new_h) / 2.0
  left = int(round(pad_w - 0.1))
  top = int(round(pad_h - 0.1))
  return gain, new_w, new_h, left, top


class _TensorRTYoloBackend:
  """Direct TensorRT backend for end-to-end YOLO engines using execute_async_v3 on a dedicated CUDA stream."""

  def __init__(self, model_path: Path, device: torch.device):
    if device.type != "cuda":
      raise ValueError("A TensorRT YOLO engine requires a CUDA device")

    from sportsai_app.inference.tensorrt_inference_model import TensorRTInferenceModel
    import tensorrt as trt

    self.device = device
    self.logger, self.runtime, self.engine, self.context = TensorRTInferenceModel.create_context(model_path)
    (self.input_name,), (self.output_name,) = TensorRTInferenceModel.get_io_names(self.engine)

    input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
    output_shape = tuple(self.engine.get_tensor_shape(self.output_name))

    if len(input_shape) != 4 or input_shape[1] != 3:
      raise ValueError(f"Expected 4D NCHW input tensor (B, 3, H, W), got {input_shape}")

    if len(output_shape) != 3 or output_shape[2] != 6:
      raise ValueError(f"Expected end-to-end output tensor (B, N, 6), got {output_shape}")

    self.dynamic_batch = input_shape[0] == -1
    self.batch_size = (
      int(self.engine.get_tensor_profile_shape(self.input_name, 0)[2][0])
      if self.dynamic_batch
      else int(input_shape[0])
    )
    self.input_h = int(input_shape[2])
    self.input_w = int(input_shape[3])
    self.num_dets = int(output_shape[1])

    self.input_dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(self.input_name)))).dtype
    self.output_dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(self.output_name)))).dtype

    self.stream = torch.cuda.Stream(self.device)
    self.pinned_u8 = torch.full(
      (self.batch_size, self.input_h, self.input_w, 3),
      LETTERBOX_COLOR,
      dtype=torch.uint8,
      pin_memory=True,
    )
    self.host_u8 = self.pinned_u8.numpy()
    self.gpu_u8 = torch.empty((self.batch_size, self.input_h, self.input_w, 3), dtype=torch.uint8, device=self.device)
    self.gpu_in = torch.empty((self.batch_size, 3, self.input_h, self.input_w), dtype=self.input_dtype, device=self.device)
    self.gpu_out = torch.empty((self.batch_size, self.num_dets, 6), dtype=self.output_dtype, device=self.device)

    if not self.dynamic_batch:
      self.context.set_tensor_address(self.input_name, self.gpu_in.data_ptr())
      self.context.set_tensor_address(self.output_name, self.gpu_out.data_ptr())

  def run(self, actual_batch: int) -> np.ndarray:
    with torch.cuda.stream(self.stream):
      if self.dynamic_batch:
        gpu_u8 = self.gpu_u8[:actual_batch]
        gpu_in = self.gpu_in[:actual_batch]
        gpu_out = self.gpu_out[:actual_batch]
        gpu_u8.copy_(self.pinned_u8[:actual_batch], non_blocking=True)
        gpu_in.copy_(gpu_u8.permute(0, 3, 1, 2))
        gpu_in.div_(255.0)
        self.context.set_input_shape(self.input_name, tuple(gpu_in.shape))
        self.context.set_tensor_address(self.input_name, gpu_in.data_ptr())
        self.context.set_tensor_address(self.output_name, gpu_out.data_ptr())
        self.context.execute_async_v3(self.stream.cuda_stream)
        return gpu_out.float().cpu().numpy()

      self.gpu_u8.copy_(self.pinned_u8, non_blocking=True)
      self.gpu_in.copy_(self.gpu_u8.permute(0, 3, 1, 2))
      self.gpu_in.div_(255.0)
      self.context.execute_async_v3(self.stream.cuda_stream)
      return self.gpu_out[:actual_batch].float().cpu().numpy()

  def close(self) -> None:
    if self.stream is not None:
      self.stream.synchronize()
      self.stream = None

    self.context = None
    self.engine = None
    self.runtime = None
    self.logger = None
    self.pinned_u8 = None
    self.host_u8 = None
    self.gpu_u8 = None
    self.gpu_in = None
    self.gpu_out = None


class _OnnxYoloBackend:
  """ONNX Runtime backend for end-to-end YOLO models with GPU IO binding when CUDA is available."""

  def __init__(self, model_path: Path, device: torch.device):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    providers = (
      [("CUDAExecutionProvider", {"device_id": device.index or 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
      if device.type == "cuda"
      else ["CPUExecutionProvider"]
    )

    self.session = ort.InferenceSession(str(model_path), options, providers=providers)
    self.device = device
    self.on_gpu = self.session.get_providers()[0] == "CUDAExecutionProvider"

    model_input = self.session.get_inputs()[0]
    model_output = self.session.get_outputs()[0]
    self.input_name = model_input.name
    self.output_name = model_output.name

    input_shape = model_input.shape
    output_shape = model_output.shape

    if len(input_shape) != 4 or input_shape[1] != 3:
      raise ValueError(f"Expected 4D NCHW input tensor (B, 3, H, W), got {input_shape}")

    if len(output_shape) != 3 or output_shape[2] != 6:
      raise ValueError(f"Expected end-to-end output tensor (B, N, 6), got {output_shape}")

    self.dynamic_batch = not isinstance(input_shape[0], int)
    self.batch_size = 16 if self.dynamic_batch else int(input_shape[0])
    self.input_h = int(input_shape[2])
    self.input_w = int(input_shape[3])

    self.is_fp16 = model_input.type == "tensor(float16)"
    self.np_dtype = np.float16 if self.is_fp16 else np.float32
    self.torch_dtype = torch.float16 if self.is_fp16 else torch.float32

    if self.on_gpu:
      self.stream = torch.cuda.Stream(self.device)
      self.pinned_u8 = torch.full(
        (self.batch_size, self.input_h, self.input_w, 3),
        LETTERBOX_COLOR,
        dtype=torch.uint8,
        pin_memory=True,
      )
      self.host_u8 = self.pinned_u8.numpy()
      self.gpu_u8 = torch.empty((self.batch_size, self.input_h, self.input_w, 3), dtype=torch.uint8, device=self.device)
      self.gpu_in = torch.empty((self.batch_size, 3, self.input_h, self.input_w), dtype=self.torch_dtype, device=self.device)
    else:
      self.stream = None
      self.pinned_u8 = None
      self.host_u8 = np.full((self.batch_size, self.input_h, self.input_w, 3), LETTERBOX_COLOR, dtype=np.uint8)
      self.gpu_u8 = None
      self.gpu_in = None

  def run(self, actual_batch: int) -> np.ndarray:
    run_batch = actual_batch if self.dynamic_batch else self.batch_size

    if not self.on_gpu:
      batch = np.ascontiguousarray(self.host_u8[:run_batch].transpose(0, 3, 1, 2), dtype=self.np_dtype)
      batch *= np.array(1.0 / 255.0, dtype=self.np_dtype)
      output = self.session.run([self.output_name], {self.input_name: batch})[0]
      return np.asarray(output[:actual_batch], dtype=np.float32)

    with torch.cuda.stream(self.stream):
      gpu_u8 = self.gpu_u8[:run_batch]
      gpu_in = self.gpu_in[:run_batch]
      gpu_u8.copy_(self.pinned_u8[:run_batch], non_blocking=True)
      gpu_in.copy_(gpu_u8.permute(0, 3, 1, 2))
      gpu_in.div_(255.0)

    # ONNX Runtime runs on its own stream: wait for preprocessing kernels before binding.
    self.stream.synchronize()

    io_binding = self.session.io_binding()
    io_binding.bind_input(
      self.input_name,
      "cuda",
      self.device.index or 0,
      self.np_dtype,
      tuple(gpu_in.shape),
      gpu_in.data_ptr(),
    )
    io_binding.bind_output(self.output_name, "cuda", self.device.index or 0)
    self.session.run_with_iobinding(io_binding)

    output = io_binding.copy_outputs_to_cpu()[0]
    return np.asarray(output[:actual_batch], dtype=np.float32)

  def close(self) -> None:
    if self.stream is not None:
      self.stream.synchronize()
      self.stream = None

    self.session = None
    self.pinned_u8 = None
    self.host_u8 = None
    self.gpu_u8 = None
    self.gpu_in = None


class YoloDetector:
  """Direct TensorRT/ONNX runner for end-to-end YOLO detection models (e.g. YOLO26).

  Avoids Ultralytics' RGB->BGR->RGB round-trip, GIL-holding numpy stack/transpose copies, and
  legacy default-stream execution by resizing RGB frames directly into a preallocated pinned
  letterbox buffer via OpenCV (which releases the GIL) and running inference on a dedicated CUDA stream.
  """

  def __init__(self, model_path: Path | str, device: str | None = None):
    model_path = Path(model_path)
    resolved_device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

    if model_path.suffix == ".engine":
      self.backend = _TensorRTYoloBackend(model_path, resolved_device)
    elif model_path.suffix == ".onnx":
      self.backend = _OnnxYoloBackend(model_path, resolved_device)
    else:
      raise ValueError(f"Unsupported YOLO detector model type: {model_path.suffix}")

    self.batch_size: int = self.backend.batch_size
    self.input_h: int = self.backend.input_h
    self.input_w: int = self.backend.input_w
    self._last_orig_shape: tuple[int, int] | None = None
    self.last_timings: dict[str, float] = {}

  def detect(
    self,
    images: list[np.ndarray],
    *,
    conf: float,
    classes: list[int] | None = None,
    max_det: int = 300,
  ) -> list[np.ndarray]:
    """Detect objects in a batch of RGB uint8 images.

    Returns:
      List of ``(N, 6)`` ``float32`` arrays (``[x1, y1, x2, y2, conf, cls]``) in each image's original coordinates.
    """
    if not images:
      self.last_timings = {"preprocess": 0.0, "infer": 0.0, "postprocess": 0.0, "total": 0.0}
      return []

    t_start = time.perf_counter()
    preprocess_time = 0.0
    infer_time = 0.0
    postprocess_time = 0.0

    class_filter = np.asarray(classes, dtype=np.float32) if classes is not None else None
    results: list[np.ndarray] = []

    for chunk_start in range(0, len(images), self.batch_size):
      chunk = images[chunk_start:chunk_start + self.batch_size]
      actual_batch = len(chunk)

      t0 = time.perf_counter()
      params_per_image = self._preprocess_chunk(chunk)
      t1 = time.perf_counter()
      raw_preds = self.backend.run(actual_batch)
      t2 = time.perf_counter()

      for pred, (orig_h, orig_w, gain, left, top) in zip(raw_preds, params_per_image):
        results.append(
          self._postprocess_frame(
            pred,
            orig_h=orig_h,
            orig_w=orig_w,
            gain=gain,
            left=left,
            top=top,
            conf=conf,
            class_filter=class_filter,
            max_det=max_det,
          )
        )

      t3 = time.perf_counter()
      preprocess_time += t1 - t0
      infer_time += t2 - t1
      postprocess_time += t3 - t2

    self.last_timings = {
      "preprocess": preprocess_time,
      "infer": infer_time,
      "postprocess": postprocess_time,
      "total": time.perf_counter() - t_start,
    }
    return results

  def _preprocess_chunk(self, images: list[np.ndarray]) -> list[tuple[int, int, float, int, int]]:
    host_u8 = self.backend.host_u8
    first_shape = images[0].shape[:2]
    same_shape = all(im.shape[:2] == first_shape for im in images)

    if same_shape:
      orig_h, orig_w = first_shape

      if self._last_orig_shape != first_shape:
        host_u8.fill(LETTERBOX_COLOR)
        self._last_orig_shape = first_shape

      gain, new_w, new_h, left, top = _compute_letterbox_params(orig_h, orig_w, self.input_h, self.input_w)

      for i, image in enumerate(images):
        cv2.resize(
          image,
          (new_w, new_h),
          dst=host_u8[i, top:top + new_h, left:left + new_w],
          interpolation=cv2.INTER_LINEAR,
        )

      return [(orig_h, orig_w, gain, left, top)] * len(images)

    # Heterogeneous image sizes in the same batch (e.g. player crops): clear padding region for each slot.
    self._last_orig_shape = None
    params: list[tuple[int, int, float, int, int]] = []

    for i, image in enumerate(images):
      orig_h, orig_w = image.shape[:2]
      gain, new_w, new_h, left, top = _compute_letterbox_params(orig_h, orig_w, self.input_h, self.input_w)
      host_u8[i].fill(LETTERBOX_COLOR)
      cv2.resize(
        image,
        (new_w, new_h),
        dst=host_u8[i, top:top + new_h, left:left + new_w],
        interpolation=cv2.INTER_LINEAR,
      )
      params.append((orig_h, orig_w, gain, left, top))

    return params

  @staticmethod
  def _postprocess_frame(
    pred: np.ndarray,
    *,
    orig_h: int,
    orig_w: int,
    gain: float,
    left: int,
    top: int,
    conf: float,
    class_filter: np.ndarray | None,
    max_det: int,
  ) -> np.ndarray:
    mask = pred[:, 4] > conf

    if class_filter is not None:
      if len(class_filter) == 1:
        mask &= pred[:, 5] == class_filter[0]
      else:
        mask &= np.isin(pred[:, 5], class_filter)

    filtered = pred[mask][:max_det]

    if len(filtered) == 0:
      return np.empty((0, 6), dtype=np.float32)

    boxes = np.array(filtered, dtype=np.float32, copy=True)
    boxes[:, 0] -= left
    boxes[:, 2] -= left
    boxes[:, 1] -= top
    boxes[:, 3] -= top
    boxes[:, :4] /= gain
    np.clip(boxes[:, 0], 0.0, orig_w, out=boxes[:, 0])
    np.clip(boxes[:, 2], 0.0, orig_w, out=boxes[:, 2])
    np.clip(boxes[:, 1], 0.0, orig_h, out=boxes[:, 1])
    np.clip(boxes[:, 3], 0.0, orig_h, out=boxes[:, 3])

    return boxes

  def close(self) -> None:
    if self.backend is not None:
      self.backend.close()
      self.backend = None
