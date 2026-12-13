from pathlib import Path
from types import SimpleNamespace

import pytest
from sportsai_model.manifest import ModelType
from sportsai_model.models.person_track_model import PERSON_TRACK_IMAGE_SIZE

from sportsai_app.inference.tensorrt_export import (
  build_engine_path,
  build_parser,
  create_batch_optimization_profile,
  export_model_to_tensorrt,
  get_model_type,
)


class _FakeProfile:
  def __init__(self):
    self.shapes: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

  def set_shape(self, name, min, opt, max):
    self.shapes.append((name, min, opt, max))


class _FakeBuilder:
  def __init__(self):
    self.profile = _FakeProfile()

  def create_optimization_profile(self):
    return self.profile


class _FakeNetwork:
  def __init__(self, inputs):
    self._inputs = [SimpleNamespace(name=name, shape=shape) for name, shape in inputs]

  @property
  def num_inputs(self):
    return len(self._inputs)

  def get_input(self, index):
    return self._inputs[index]


def test_build_engine_path_naming():
  onnx = Path("C:/models/person_detection.onnx")
  assert build_engine_path(onnx, 16, 16, fp16=True) == Path("C:/models/person_detection_b16_fp16.engine")
  assert build_engine_path(onnx, 16, 16, fp16=False) == Path("C:/models/person_detection_b16_fp32.engine")
  assert build_engine_path(onnx, 32, 16, fp16=True) == Path("C:/models/person_detection_b16_32_fp16.engine")


def test_get_model_type_from_manifest():
  assert get_model_type(Path("person_detection.onnx")) == ModelType.PERSON_DETECTION
  assert get_model_type(Path("person_track.onnx")) == ModelType.PERSON_TRACK
  with pytest.raises(RuntimeError, match="Invalid model"):
    get_model_type(Path("unknown_model.onnx"))


def test_create_batch_optimization_profile_static_returns_none():
  builder = _FakeBuilder()
  network = _FakeNetwork([("images", (16, 3, 640, 640))])
  assert create_batch_optimization_profile(builder, network, 16, 16, ModelType.PERSON_DETECTION) is None


def test_create_batch_optimization_profile_dynamic_batch():
  builder = _FakeBuilder()
  network = _FakeNetwork([("images", (-1, 3, 640, 640))])
  profile = create_batch_optimization_profile(builder, network, 16, 8, ModelType.PERSON_DETECTION)
  assert profile is builder.profile
  assert builder.profile.shapes == [
    ("images", (1, 3, 640, 640), (8, 3, 640, 640), (16, 3, 640, 640)),
  ]


def test_create_batch_optimization_profile_person_track_fixes_hw():
  builder = _FakeBuilder()
  network = _FakeNetwork([("input", (-1, 3, -1, -1))])
  profile = create_batch_optimization_profile(builder, network, 16, 16, ModelType.PERSON_TRACK)
  h, w = PERSON_TRACK_IMAGE_SIZE
  assert profile is builder.profile
  assert builder.profile.shapes == [
    ("input", (1, 3, h, w), (16, 3, h, w), (16, 3, h, w)),
  ]


def test_export_validates_batch_sizes(tmp_path: Path):
  dummy = tmp_path / "person_detection.onnx"
  dummy.write_bytes(b"")

  with pytest.raises(ValueError, match="batch_size"):
    export_model_to_tensorrt(dummy, batch_size=0)

  with pytest.raises(ValueError, match="opt_batch_size"):
    export_model_to_tensorrt(dummy, batch_size=8, opt_batch_size=16)

  with pytest.raises(FileNotFoundError):
    export_model_to_tensorrt(tmp_path / "missing.onnx", batch_size=4)


def test_cli_parser_args():
  parser = build_parser()
  args = parser.parse_args(["--model", "foo.onnx", "--batch-size", "16", "--fp16", "--json-result"])
  assert args.model == Path("foo.onnx")
  assert args.batch_size == 16
  assert args.opt_batch_size is None
  assert args.fp16 is True
  assert args.json_result is True
