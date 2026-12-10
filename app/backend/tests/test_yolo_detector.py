from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from sportsai_app.constants import MODELS_FOLDER
from sportsai_app.inference.yolo_detector import (
  LETTERBOX_COLOR,
  YoloDetector,
  _OnnxYoloBackend,
  _TensorRTYoloBackend,
  _compute_letterbox_params,
)


class _FakeBackend:
  def __init__(self, batch_size: int, input_h: int, input_w: int, outputs: list[np.ndarray]):
    self.batch_size = batch_size
    self.input_h = input_h
    self.input_w = input_w
    self.host_u8 = np.full((batch_size, input_h, input_w, 3), LETTERBOX_COLOR, dtype=np.uint8)
    self._outputs = list(outputs)
    self.calls: list[tuple[int, np.ndarray]] = []
    self.closed = False

  def run(self, actual_batch: int) -> np.ndarray:
    self.calls.append((actual_batch, self.host_u8.copy()))
    return self._outputs.pop(0)[:actual_batch]

  def close(self) -> None:
    self.closed = True


def _make_detector(backend: _FakeBackend) -> YoloDetector:
  det = object.__new__(YoloDetector)
  det.backend = backend
  det.batch_size = backend.batch_size
  det.input_h = backend.input_h
  det.input_w = backend.input_w
  det._last_orig_shape = None
  det.last_timings = {}
  return det


def test_compute_letterbox_params_1080p_to_544x960():
  gain, new_w, new_h, left, top = _compute_letterbox_params(1080, 1920, 544, 960)
  assert gain == pytest.approx(0.5)
  assert (new_w, new_h) == (960, 540)
  assert (left, top) == (0, 2)


def test_compute_letterbox_params_tall_crop_to_square():
  gain, new_w, new_h, left, top = _compute_letterbox_params(112, 56, 224, 224)
  assert gain == pytest.approx(2.0)
  assert (new_w, new_h) == (112, 224)
  assert (left, top) == (56, 0)


def test_detect_empty_images():
  backend = _FakeBackend(batch_size=4, input_h=544, input_w=960, outputs=[])
  det = _make_detector(backend)
  assert det.detect([], conf=0.1) == []
  assert backend.calls == []


def test_detect_filters_unpads_unscales_and_clips():
  raw = np.zeros((4, 6, 6), dtype=np.float32)
  # Frame 0 detections in (544, 960) letterbox space (pad top=2, gain=0.5):
  raw[0, 0] = [10.0, 12.0, 110.0, 212.0, 0.9, 0.0]    # person, kept -> [20, 20, 220, 420]
  raw[0, 1] = [50.0, 52.0, 150.0, 152.0, 0.85, 2.0]   # car (cls=2), filtered out
  raw[0, 2] = [-10.0, 0.0, 1000.0, 544.0, 0.5, 0.0]   # person, clipped to [0, 0, 1920, 1080]
  raw[0, 3] = [10.0, 10.0, 20.0, 20.0, 0.05, 0.0]     # below conf=0.1, filtered out
  raw[0, 4] = [30.0, 32.0, 40.0, 42.0, 0.4, 0.0]      # person, dropped by max_det=2

  backend = _FakeBackend(batch_size=4, input_h=544, input_w=960, outputs=[raw])
  det = _make_detector(backend)

  img = np.full((1080, 1920, 3), 200, dtype=np.uint8)
  results = det.detect([img], conf=0.1, classes=[0], max_det=2)

  assert len(results) == 1
  assert backend.calls[0][0] == 1

  # Check letterbox border pixels are 114 and interior pixels are 200
  buf = backend.calls[0][1]
  assert np.all(buf[0, :2] == LETTERBOX_COLOR)
  assert np.all(buf[0, -2:] == LETTERBOX_COLOR)
  assert np.all(buf[0, 2:542] == 200)

  boxes = results[0]
  assert boxes.dtype == np.float32
  assert boxes.shape == (2, 6)
  np.testing.assert_allclose(boxes[0, :4], [20.0, 20.0, 220.0, 420.0])
  assert boxes[0, 4] == pytest.approx(0.9)
  assert boxes[0, 5] == pytest.approx(0.0)
  np.testing.assert_allclose(boxes[1, :4], [0.0, 0.0, 1920.0, 1080.0])


def test_detect_returns_empty_array_when_no_boxes_pass():
  raw = np.zeros((2, 5, 6), dtype=np.float32)
  backend = _FakeBackend(batch_size=2, input_h=224, input_w=224, outputs=[raw])
  det = _make_detector(backend)

  img = np.zeros((100, 50, 3), dtype=np.uint8)
  results = det.detect([img], conf=0.5)

  assert len(results) == 1
  assert results[0].shape == (0, 6)
  assert results[0].dtype == np.float32


def test_detect_heterogeneous_crop_sizes_and_chunking():
  raw1 = np.zeros((2, 2, 6), dtype=np.float32)
  # Crop 0: 112x56 -> 224x224 (gain=2.0, left=56, top=0)
  raw1[0, 0] = [66.0, 20.0, 106.0, 100.0, 0.8, 0.0]  # -> [5, 10, 25, 50]
  # Crop 1: 56x112 -> 224x224 (gain=2.0, left=0, top=56)
  raw1[1, 0] = [20.0, 66.0, 100.0, 106.0, 0.7, 0.0]  # -> [10, 5, 50, 25]

  raw2 = np.zeros((2, 2, 6), dtype=np.float32)
  # Crop 2: 224x224 -> 224x224 (gain=1.0, left=0, top=0)
  raw2[0, 0] = [10.0, 20.0, 30.0, 40.0, 0.9, 0.0]

  backend = _FakeBackend(batch_size=2, input_h=224, input_w=224, outputs=[raw1, raw2])
  det = _make_detector(backend)

  c0 = np.full((112, 56, 3), 255, dtype=np.uint8)
  c1 = np.full((56, 112, 3), 255, dtype=np.uint8)
  c2 = np.full((224, 224, 3), 255, dtype=np.uint8)

  results = det.detect([c0, c1, c2], conf=0.5, max_det=2)

  assert len(results) == 3
  assert [c[0] for c in backend.calls] == [2, 1]

  # Verify per-slot padding in heterogeneous chunk 0
  buf0 = backend.calls[0][1]
  assert np.all(buf0[0, :, :56] == LETTERBOX_COLOR)
  assert np.all(buf0[0, :, 56:168] == 255)
  assert np.all(buf0[1, :56, :] == LETTERBOX_COLOR)
  assert np.all(buf0[1, 56:168, :] == 255)

  np.testing.assert_allclose(results[0][0, :4], [5.0, 10.0, 25.0, 50.0])
  np.testing.assert_allclose(results[1][0, :4], [10.0, 5.0, 50.0, 25.0])
  np.testing.assert_allclose(results[2][0, :4], [10.0, 20.0, 30.0, 40.0])


def test_detect_refills_padding_on_resolution_change():
  raw1 = np.zeros((1, 1, 6), dtype=np.float32)
  raw2 = np.zeros((1, 1, 6), dtype=np.float32)
  backend = _FakeBackend(batch_size=1, input_h=224, input_w=224, outputs=[raw1, raw2])
  det = _make_detector(backend)

  # First call fills entire 224x224 buffer with 255
  det.detect([np.full((224, 224, 3), 255, dtype=np.uint8)], conf=0.5)
  # Second call has letterbox border; stale 255 pixels must be cleared to 114
  det.detect([np.full((112, 224, 3), 10, dtype=np.uint8)], conf=0.5)

  buf2 = backend.calls[1][1]
  assert np.all(buf2[0, :56, :] == LETTERBOX_COLOR)
  assert np.all(buf2[0, 56:168, :] == 10)
  assert np.all(buf2[0, 168:, :] == LETTERBOX_COLOR)


def test_backends_and_detector_close_are_idempotent():
  trt_backend = object.__new__(_TensorRTYoloBackend)
  trt_stream = MagicMock()
  trt_backend.stream = trt_stream
  trt_backend.context = MagicMock()
  trt_backend.engine = MagicMock()
  trt_backend.runtime = MagicMock()
  trt_backend.logger = MagicMock()
  trt_backend.pinned_u8 = MagicMock()
  trt_backend.host_u8 = MagicMock()
  trt_backend.gpu_u8 = MagicMock()
  trt_backend.gpu_in = MagicMock()
  trt_backend.gpu_out = MagicMock()

  trt_backend.close()
  trt_stream.synchronize.assert_called_once()
  assert trt_backend.context is None
  assert trt_backend.stream is None
  trt_backend.close()
  trt_stream.synchronize.assert_called_once()

  onnx_backend = object.__new__(_OnnxYoloBackend)
  onnx_stream = MagicMock()
  onnx_backend.stream = onnx_stream
  onnx_backend.session = MagicMock()
  onnx_backend.pinned_u8 = MagicMock()
  onnx_backend.host_u8 = MagicMock()
  onnx_backend.gpu_u8 = MagicMock()
  onnx_backend.gpu_in = MagicMock()

  onnx_backend.close()
  onnx_stream.synchronize.assert_called_once()
  assert onnx_backend.session is None
  assert onnx_backend.stream is None
  onnx_backend.close()
  onnx_stream.synchronize.assert_called_once()

  fake_backend = _FakeBackend(batch_size=1, input_h=224, input_w=224, outputs=[])
  det = _make_detector(fake_backend)
  det.close()
  assert fake_backend.closed
  assert det.backend is None
  det.close()


def test_unsupported_model_suffix_raises():
  with pytest.raises(ValueError, match="Unsupported YOLO detector model type"):
    YoloDetector(Path("model.pt"))


@pytest.mark.parametrize(
  "model_file,img_shape,classes,max_det",
  [
    ("person_detection_b16_fp16.engine", (1080, 1920, 3), [0], 30),
    ("person_detection.onnx", (1080, 1920, 3), [0], 30),
    ("jersey_num_region_detection_b16_fp16.engine", (120, 60, 3), None, 2),
    ("jersey_num_region_detection.onnx", (120, 60, 3), None, 2),
  ],
)
def test_real_model_smoke(model_file, img_shape, classes, max_det):
  model_path = MODELS_FOLDER / model_file
  if not model_path.is_file():
    pytest.skip(f"Model file not present: {model_path}")
  if model_path.suffix == ".engine" and not torch.cuda.is_available():
    pytest.skip("CUDA not available for TensorRT engine test")

  detector = YoloDetector(model_path)
  try:
    h, w = img_shape[:2]
    images = [np.zeros(img_shape, dtype=np.uint8), np.full(img_shape, 128, dtype=np.uint8)]
    outputs = detector.detect(images, conf=0.1, classes=classes, max_det=max_det)

    assert len(outputs) == 2
    for boxes in outputs:
      assert boxes.ndim == 2
      assert boxes.shape[1] == 6
      assert boxes.dtype == np.float32
      assert len(boxes) <= max_det
      if len(boxes) > 0:
        assert np.all(boxes[:, 0] >= 0) and np.all(boxes[:, 2] <= w)
        assert np.all(boxes[:, 1] >= 0) and np.all(boxes[:, 3] <= h)
        assert np.all(boxes[:, 4] > 0.1)
        if classes is not None:
          assert np.all(np.isin(boxes[:, 5], classes))
  finally:
    detector.close()
