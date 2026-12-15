from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import sys
import threading
import types
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
import httpx
import pytest
from sportsai_model.manifest import Manifest, ModelManifest, ModelType

from sportsai_app.services import model_manager as mm_module
from sportsai_app.services.model_manager import (
  ActiveModelRuntime,
  ModelItemStatus,
  ModelManager,
  ModelRuntime,
  ModelSettings,
  read_model_settings,
  write_model_settings,
)
from sportsai_app.services.tensorrt_manager import (
  ExportCancelledError,
  ExportLogBuffer,
  ExportResult,
  ExportTarget,
  TensorRtEngineMeta,
  TensorRtEngineStatus,
  TensorRtEnvironmentState,
  build_expected_engine_file_name,
  delete_engines_for_model,
  discover_engine_for_model,
  get_engine_meta_path,
  inspect_tensorrt_engine,
  is_managed_engine_path,
  read_engine_meta,
  run_export_subprocess,
  write_engine_meta,
)


_TEST_BATCH_SIZES: dict[ModelType, int] = {
  ModelType.SCENE_CLASS: 4,
  ModelType.EVENT_CLASS: 1,
  ModelType.PERSON_DETECTION: 16,
  ModelType.PERSON_TRACK: 16,
  ModelType.PERSON_CLASS: 16,
  ModelType.JERSEY_NUM_REGION_DETECTION: 16,
  ModelType.JERSEY_NUM_CLASS: 16,
}


def _make_manifest(files: dict[str, bytes] | None = None) -> Manifest:
  files = files or {}
  models: dict[ModelType, ModelManifest] = {}
  type_by_file = {
    "scene_class.onnx": ModelType.SCENE_CLASS,
    "event_class.onnx": ModelType.EVENT_CLASS,
    "person_detection.onnx": ModelType.PERSON_DETECTION,
    "person_track.onnx": ModelType.PERSON_TRACK,
    "person_class.onnx": ModelType.PERSON_CLASS,
    "jersey_num_region_detection.onnx": ModelType.JERSEY_NUM_REGION_DETECTION,
    "jersey_num_class.onnx": ModelType.JERSEY_NUM_CLASS,
  }
  from sportsai_model.models.event_class_model import EVENT_CLASS_OUTPUT_REPLAY, EVENT_CLASS_OUTPUT_SCORING
  from sportsai_model.models.jersey_num_class_model import (
    JERSEY_NUM_CLASS_OUTPUT_DIGIT_1,
    JERSEY_NUM_CLASS_OUTPUT_DIGIT_10,
    JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH,
  )
  from sportsai_model.models.person_class_model import (
    PERSON_CLASS_OUTPUT_JERSEY_NUM_VISIBLE,
    PERSON_CLASS_OUTPUT_SIDE,
    PERSON_CLASS_OUTPUT_TYPE,
  )
  from sportsai_model.models.scene_class_model import SCENE_CLASS_OUTPUT_CUT, SCENE_CLASS_OUTPUT_SCENE

  thresholds_by_type = {
    ModelType.SCENE_CLASS: {SCENE_CLASS_OUTPUT_SCENE: [0.5], SCENE_CLASS_OUTPUT_CUT: [0.5]},
    ModelType.EVENT_CLASS: {EVENT_CLASS_OUTPUT_REPLAY: 0.5, EVENT_CLASS_OUTPUT_SCORING: 0.5},
    ModelType.PERSON_CLASS: {
      PERSON_CLASS_OUTPUT_TYPE: [0.5],
      PERSON_CLASS_OUTPUT_SIDE: [0.5],
      PERSON_CLASS_OUTPUT_JERSEY_NUM_VISIBLE: 0.5,
    },
    ModelType.JERSEY_NUM_CLASS: {
      JERSEY_NUM_CLASS_OUTPUT_DIGIT_10: [0.5],
      JERSEY_NUM_CLASS_OUTPUT_DIGIT_1: [0.5],
      JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH: [0.5],
    },
  }
  for file_name, model_type in type_by_file.items():
    data = files.get(file_name, f"default-{file_name}".encode())
    models[model_type] = ModelManifest(
      file=file_name,
      size=len(data),
      sha256=hashlib.sha256(data).hexdigest(),
      thresholds=thresholds_by_type.get(model_type),
    )
  return Manifest(
    version="0.1",
    tag="models-v0.1",
    repository="example/repo",
    base_url="https://example.test/models/",
    models=models,
  )


def _mock_client_factory(payloads: dict[str, bytes]):
  def factory() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
      file_name = request.url.path.rsplit("/", 1)[-1]
      if file_name not in payloads:
        return httpx.Response(404, request=request)
      data = payloads[file_name]
      return httpx.Response(
        200,
        headers={"content-length": str(len(data))},
        content=data,
        request=request,
      )

    return httpx.Client(transport=httpx.MockTransport(handler))

  return factory


def _write_ready_engine(
  models_dir: Path,
  *,
  model_key: str,
  onnx_file: str,
  onnx_sha256: str,
  batch_size: int = 16,
  fp16: bool = True,
  trt_version: str = "11.5.0.63",
  gpu_name: str = "NVIDIA RTX 4090",
  exported_at: str = "2026-12-15T12:00:00Z",
  payload: bytes = b"engine-bytes",
) -> Path:
  engine_file = build_expected_engine_file_name(onnx_file, batch_size, fp16)
  engine_path = models_dir / engine_file
  engine_path.write_bytes(payload)
  write_engine_meta(
    engine_path,
    TensorRtEngineMeta(
      model_type=model_key,
      engine_file=engine_file,
      source_onnx_file=onnx_file,
      source_onnx_sha256=onnx_sha256,
      batch_size=batch_size,
      opt_batch_size=batch_size,
      fp16=fp16,
      tensorrt_version=trt_version,
      gpu_name=gpu_name,
      exported_at=exported_at,
    ),
  )
  return engine_path


def test_run_export_subprocess_parses_result_cleans_old_engines_and_writes_meta(tmp_path: Path):
  onnx_path = tmp_path / "person_detection.onnx"
  onnx_path.write_bytes(b"onnx-data")
  old_engine = _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256="oldsha",
    batch_size=8,
    fp16=False,
  )
  expected_output = tmp_path / "person_detection_b16_fp16.engine"

  class FakePopen:
    def __init__(self, cmd, **kwargs):
      self.cmd = cmd
      self.pid = 99999
      self._returncode = None
      expected_output.write_bytes(b"new-trt-engine")
      result_line = json.dumps(
        {
          "engine_path": str(expected_output),
          "engine_file": expected_output.name,
          "size": len(b"new-trt-engine"),
          "tensorrt_version": "11.5.0.63",
        }
      )
      self.stdout = io.StringIO(
        "[red] Building engine...\n"
        f"TENSORRT_EXPORT_RESULT={result_line}\n"
      )

    def poll(self):
      return self._returncode

    def wait(self, timeout=None):
      self._returncode = 0
      return 0

  logs: list[str] = []
  raw_lines: list[str] = []
  trt_env = TensorRtEnvironmentState(
    probed=True,
    probing=False,
    cuda_available=True,
    gpu_name="NVIDIA RTX 4090",
    tensorrt_installed=True,
    tensorrt_version="11.5.0.63",
    exporting=True,
  )
  target = ExportTarget(
    type=ModelType.PERSON_DETECTION,
    onnx_path=onnx_path,
    onnx_file="person_detection.onnx",
    onnx_sha256="newsha",
    batch_size=16,
  )

  with patch("sportsai_app.services.tensorrt_manager.subprocess.Popen", FakePopen):
    result = run_export_subprocess(
      target,
      fp16=True,
      trt_env=trt_env,
      cancel_event=threading.Event(),
      on_log=logs.append,
      on_output_line=raw_lines.append,
    )

  assert result.engine_file == "person_detection_b16_fp16.engine"
  assert result.engine_size == len(b"new-trt-engine")
  assert result.tensorrt_version == "11.5.0.63"
  assert not old_engine.exists()
  assert not get_engine_meta_path(old_engine).exists()
  meta = read_engine_meta(expected_output)
  assert meta is not None
  assert meta.model_type == "personDetection"
  assert meta.source_onnx_sha256 == "newsha"
  assert meta.batch_size == 16
  assert meta.fp16 is True
  # Rich markup brackets in subprocess logs must be escaped for dashboard, unescaped for web terminal, and result line filtered out
  assert logs == ["\\[red] Building engine..."]
  assert raw_lines == ["[red] Building engine..."]


def test_engine_naming_and_meta_roundtrip(tmp_path: Path):
  assert build_expected_engine_file_name("person_detection.onnx", 16, True) == "person_detection_b16_fp16.engine"
  assert build_expected_engine_file_name("scene_class.onnx", 4, False) == "scene_class_b4_fp32.engine"

  engine_path = tmp_path / "person_detection_b16_fp16.engine"
  engine_path.write_bytes(b"abc")
  meta = TensorRtEngineMeta(
    model_type="personDetection",
    engine_file=engine_path.name,
    source_onnx_file="person_detection.onnx",
    source_onnx_sha256="deadbeef",
    batch_size=16,
    opt_batch_size=16,
    fp16=True,
    tensorrt_version="11.5.0.63",
    gpu_name="NVIDIA RTX 4090",
    exported_at="2026-12-15T12:00:00Z",
  )
  write_engine_meta(engine_path, meta)

  # Verify launcher-compatible camelCase JSON keys
  raw = json.loads(get_engine_meta_path(engine_path).read_text(encoding="utf-8"))
  assert raw["modelType"] == "personDetection"
  assert raw["engineFile"] == "person_detection_b16_fp16.engine"
  assert raw["sourceOnnxFile"] == "person_detection.onnx"
  assert raw["sourceOnnxSha256"] == "deadbeef"
  assert raw["batchSize"] == 16
  assert raw["optBatchSize"] == 16
  assert raw["fp16"] is True
  assert raw["tensorrtVersion"] == "11.5.0.63"
  assert raw["gpuName"] == "NVIDIA RTX 4090"

  assert read_engine_meta(engine_path) == meta


def test_discover_engine_prefers_expected_else_newest_and_filters_model_key(tmp_path: Path):
  _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256="aaa",
    batch_size=16,
    fp16=True,
    exported_at="2026-01-01T00:00:00Z",
  )
  _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256="aaa",
    batch_size=16,
    fp16=False,
    exported_at="2026-06-01T00:00:00Z",
  )
  # Conflicting model key must be ignored
  foreign = tmp_path / "person_detection_b32_fp16.engine"
  foreign.write_bytes(b"foreign")
  write_engine_meta(
    foreign,
    TensorRtEngineMeta(
      model_type="otherModel",
      engine_file=foreign.name,
      source_onnx_file="person_detection.onnx",
      source_onnx_sha256="aaa",
      batch_size=32,
      opt_batch_size=32,
      fp16=True,
      tensorrt_version="11.5.0.63",
      gpu_name="GPU",
      exported_at="2026-12-01T00:00:00Z",
    ),
  )

  # Exact preferred match wins even when older
  found_fp16 = discover_engine_for_model(tmp_path, "personDetection", "person_detection.onnx", 16, True)
  assert found_fp16 is not None
  assert found_fp16.engine_file == "person_detection_b16_fp16.engine"

  # When exact match does not exist, newest matching modelKey wins (ignoring foreign modelKey)
  found_b8 = discover_engine_for_model(tmp_path, "personDetection", "person_detection.onnx", 8, True)
  assert found_b8 is not None
  assert found_b8.engine_file == "person_detection_b16_fp32.engine"


def test_inspect_tensorrt_engine_stale_reasons(tmp_path: Path):
  trt_env = TensorRtEnvironmentState(
    probed=True,
    probing=False,
    cuda_available=True,
    gpu_name="NVIDIA RTX 4090",
    tensorrt_installed=True,
    tensorrt_version="11.5.0.63",
    exporting=False,
  )

  # Missing engine -> NONE
  state = inspect_tensorrt_engine(tmp_path, ModelType.PERSON_DETECTION, "person_detection.onnx", "sha1", 16, True, trt_env)
  assert state.status == TensorRtEngineStatus.NONE
  assert state.fp16 is True
  assert state.built_fp16 is None

  # Engine without meta -> STALE
  bare = tmp_path / "person_detection_b16_fp16.engine"
  bare.write_bytes(b"raw")
  state = inspect_tensorrt_engine(tmp_path, ModelType.PERSON_DETECTION, "person_detection.onnx", "sha1", 16, True, trt_env)
  assert state.status == TensorRtEngineStatus.STALE
  assert state.stale_reason is not None and "Missing build metadata" in state.stale_reason

  # Ready engine -> READY
  _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256="sha1",
    batch_size=16,
    fp16=True,
    trt_version="11.5.0.63",
    gpu_name="NVIDIA RTX 4090",
  )
  state = inspect_tensorrt_engine(tmp_path, ModelType.PERSON_DETECTION, "person_detection.onnx", "sha1", 16, True, trt_env)
  assert state.status == TensorRtEngineStatus.READY
  assert state.stale_reason is None
  assert state.built_batch_size == 16
  assert state.fp16 is True
  assert state.built_fp16 is True

  # SHA mismatch + TRT version change + GPU change + batch size increased
  changed_env = TensorRtEnvironmentState(
    probed=True,
    probing=False,
    cuda_available=True,
    gpu_name="NVIDIA RTX 5090",
    tensorrt_installed=True,
    tensorrt_version="12.0.0.0",
    exporting=False,
  )
  state = inspect_tensorrt_engine(tmp_path, ModelType.PERSON_DETECTION, "person_detection.onnx", "sha2", 32, True, changed_env)
  assert state.status == TensorRtEngineStatus.STALE
  assert state.stale_reason is not None
  assert "Source ONNX model changed" in state.stale_reason
  assert "TensorRT version changed" in state.stale_reason
  assert "GPU changed" in state.stale_reason
  assert "Batch size increased" in state.stale_reason


def test_model_settings_persistence_and_delete_engines(tmp_path: Path):
  # Defaults when missing
  assert read_model_settings(tmp_path) == ModelSettings(tensorrt_fp16={}, model_runtimes={})

  # Corrupt JSON falls back cleanly
  (tmp_path / "model-settings.json").write_text("{not-json", encoding="utf-8")
  assert read_model_settings(tmp_path) == ModelSettings(tensorrt_fp16={}, model_runtimes={})

  write_model_settings(
    tmp_path,
    ModelSettings(
      tensorrt_fp16={ModelType.PERSON_DETECTION: False, ModelType.SCENE_CLASS: True},
      model_runtimes={ModelType.PERSON_DETECTION: ModelRuntime.TENSORRT, ModelType.SCENE_CLASS: ModelRuntime.ONNX},
    ),
  )
  loaded = read_model_settings(tmp_path)
  assert loaded.tensorrt_fp16 == {
    ModelType.PERSON_DETECTION: False,
    ModelType.SCENE_CLASS: True,
  }
  assert loaded.model_runtimes == {
    ModelType.PERSON_DETECTION: ModelRuntime.TENSORRT,
    ModelType.SCENE_CLASS: ModelRuntime.ONNX,
  }

  # Delete engines removes .engine, .meta.json, .part for target model only
  eng1 = _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256="sha1",
  )
  part1 = Path(f"{eng1}.part")
  part1.write_bytes(b"partial")
  eng2 = _write_ready_engine(
    tmp_path,
    model_key="sceneClass",
    onnx_file="scene_class.onnx",
    onnx_sha256="sha2",
    batch_size=4,
  )

  assert delete_engines_for_model(tmp_path, "personDetection", "person_detection.onnx") is True
  assert not eng1.exists()
  assert not get_engine_meta_path(eng1).exists()
  assert not part1.exists()
  assert eng2.exists()
  assert get_engine_meta_path(eng2).exists()


def test_managed_engine_override_vs_unmanaged_custom_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "person_detection.onnx": b"det-onnx",
    "scene_class.onnx": b"scene-onnx",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  (tmp_path / "person_detection.onnx").write_bytes(payloads["person_detection.onnx"])
  managed_engine = _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256=manifest.models[ModelType.PERSON_DETECTION].sha256,
  )
  # Unmanaged .engine without .meta.json -> stays Custom
  unmanaged_engine = tmp_path / "scene_class_b4_fp16.engine"
  unmanaged_engine.write_bytes(b"custom-engine")

  assert is_managed_engine_path(managed_engine, tmp_path, "personDetection", "person_detection.onnx") is True
  assert is_managed_engine_path(unmanaged_engine, tmp_path, "sceneClass", "scene_class.onnx") is False

  manager = ModelManager(
    probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"),
  )
  manager.initialise(
    models_dir=tmp_path,
    batch_sizes=_TEST_BATCH_SIZES,
    model_overrides={
      ModelType.PERSON_DETECTION: managed_engine,
      ModelType.SCENE_CLASS: unmanaged_engine,
    },
  )

  state = manager.inspect(force=False)
  by_key = {m.type: m for m in state.models}

  assert by_key["personDetection"].is_custom is False
  assert by_key["personDetection"].status == ModelItemStatus.VALID
  assert by_key["personDetection"].preferred_runtime == ModelRuntime.TENSORRT
  assert by_key["personDetection"].active_runtime == ActiveModelRuntime.TENSORRT
  assert by_key["personDetection"].tensorrt.status == TensorRtEngineStatus.READY
  assert manager.model_paths[ModelType.PERSON_DETECTION] == managed_engine.resolve()

  assert by_key["sceneClass"].is_custom is True
  assert by_key["sceneClass"].status == ModelItemStatus.CUSTOM_OK
  assert by_key["sceneClass"].active_runtime == ActiveModelRuntime.CUSTOM
  assert manager.model_paths[ModelType.SCENE_CLASS] == unmanaged_engine.resolve()


def test_runtime_toggle_fp16_and_delete_persist_and_update_model_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {"person_detection.onnx": b"det-bytes"}
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)
  (tmp_path / "person_detection.onnx").write_bytes(payloads["person_detection.onnx"])
  engine_path = _write_ready_engine(
    tmp_path,
    model_key="personDetection",
    onnx_file="person_detection.onnx",
    onnx_sha256=manifest.models[ModelType.PERSON_DETECTION].sha256,
  )

  probe = lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63")
  manager = ModelManager(probe_fn=probe)
  manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)
  state = manager.inspect()
  by_key = {m.type: m for m in state.models}

  # Default runtime is ONNX even when engine is ready
  assert by_key["personDetection"].preferred_runtime == ModelRuntime.ONNX
  assert by_key["personDetection"].active_runtime == ActiveModelRuntime.ONNX
  assert manager.model_paths[ModelType.PERSON_DETECTION] == (tmp_path / "person_detection.onnx").resolve()

  # Switch to TensorRT
  state = manager.set_model_runtime(ModelType.PERSON_DETECTION, ModelRuntime.TENSORRT)
  by_key = {m.type: m for m in state.models}
  assert by_key["personDetection"].active_runtime == ActiveModelRuntime.TENSORRT
  assert manager.model_paths[ModelType.PERSON_DETECTION] == engine_path.resolve()

  # Toggle precision to FP16 for personDetection only and verify persistence across re-initialisation
  state = manager.set_tensorrt_fp16(ModelType.PERSON_DETECTION, True)
  by_key = {m.type: m for m in state.models}
  assert by_key[ModelType.PERSON_DETECTION].tensorrt.fp16 is True
  assert by_key[ModelType.PERSON_DETECTION].tensorrt.built_fp16 is True
  assert by_key[ModelType.SCENE_CLASS].tensorrt.fp16 is False

  reloaded = ModelManager(probe_fn=probe)
  reloaded.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)
  reloaded_state = reloaded.inspect()
  reloaded_by_key = {m.type: m for m in reloaded_state.models}
  assert reloaded_by_key[ModelType.PERSON_DETECTION].tensorrt.fp16 is True
  assert reloaded_by_key[ModelType.SCENE_CLASS].tensorrt.fp16 is False
  assert reloaded_by_key["personDetection"].preferred_runtime == ModelRuntime.TENSORRT
  assert reloaded_by_key["personDetection"].active_runtime == ActiveModelRuntime.TENSORRT
  assert reloaded.model_paths[ModelType.PERSON_DETECTION] == engine_path.resolve()

  # Delete TensorRT engine resets runtime to ONNX and removes files
  after_delete = reloaded.delete_tensorrt_engine(ModelType.PERSON_DETECTION)
  del_item = {m.type: m for m in after_delete.models}[ModelType.PERSON_DETECTION]
  assert del_item.tensorrt.status == TensorRtEngineStatus.NONE
  assert del_item.preferred_runtime == ModelRuntime.ONNX
  assert del_item.active_runtime == ActiveModelRuntime.ONNX
  assert reloaded.model_paths[ModelType.PERSON_DETECTION] == (tmp_path / "person_detection.onnx").resolve()
  assert not engine_path.exists()


def test_start_export_tensorrt_auto_downloads_onnx_and_handles_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "scene_class.onnx": b"scene-1",
    "event_class.onnx": b"event-2",
    "person_detection.onnx": b"det-3",
    "person_track.onnx": b"track-4",
    "person_class.onnx": b"person-5",
    "jersey_num_region_detection.onnx": b"jdet-6",
    "jersey_num_class.onnx": b"jcls-7",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  exported_targets: list[ModelType] = []

  def fake_export_runner(
    target: ExportTarget,
    *,
    fp16: bool,
    trt_env: TensorRtEnvironmentState,
    cancel_event: threading.Event,
    on_log=None,
    on_process_change=None,
  ) -> ExportResult:
    exported_targets.append(target.type)
    assert target.onnx_path.is_file()
    if target.type == ModelType.EVENT_CLASS:
      raise RuntimeError("builder failed")
    eng_path = _write_ready_engine(
      target.onnx_path.parent,
      model_key=target.type,
      onnx_file=target.onnx_file,
      onnx_sha256=target.onnx_sha256,
      batch_size=target.batch_size,
      fp16=fp16,
      trt_version=trt_env.tensorrt_version or "11.5.0.63",
      gpu_name=trt_env.gpu_name or "NVIDIA RTX 4090",
      payload=b"built-engine",
    )
    return ExportResult(
      engine_file=eng_path.name,
      engine_path=eng_path,
      engine_size=len(b"built-engine"),
      tensorrt_version="11.5.0.63",
    )

  manager = ModelManager(
    client_factory=_mock_client_factory(payloads),
    probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"),
    export_runner=fake_export_runner,
  )
  manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  # Export 2 models while ONNX files are still missing -> auto-downloads source ONNX first
  assert manager.start_export_tensorrt([ModelType.SCENE_CLASS, ModelType.EVENT_CLASS]) is True
  manager.wait_for_export(timeout=5.0)

  state = manager.get_state()
  by_key = {m.type: m for m in state.models}
  assert exported_targets == ["sceneClass", "eventClass"]
  assert state.tensorrt.exporting is False
  assert state.tensorrt.error_message is not None and "builder failed" in state.tensorrt.error_message
  assert by_key["sceneClass"].status == ModelItemStatus.VALID
  assert by_key["sceneClass"].tensorrt.status == TensorRtEngineStatus.READY
  assert by_key["sceneClass"].preferred_runtime == ModelRuntime.TENSORRT
  assert by_key["sceneClass"].active_runtime == ActiveModelRuntime.TENSORRT
  assert manager.model_paths[ModelType.SCENE_CLASS].name == "scene_class_b4_fp32.engine"

  assert by_key["eventClass"].status == ModelItemStatus.VALID
  assert by_key["eventClass"].tensorrt.status == TensorRtEngineStatus.ERROR
  assert by_key["eventClass"].tensorrt.error_message == "builder failed"
  assert by_key["eventClass"].active_runtime == ActiveModelRuntime.ONNX


def test_cancel_export_aborts_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {"scene_class.onnx": b"scene-1"}
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)
  (tmp_path / "scene_class.onnx").write_bytes(payloads["scene_class.onnx"])

  started = threading.Event()

  def slow_export_runner(
    target: ExportTarget,
    *,
    fp16: bool,
    trt_env: TensorRtEnvironmentState,
    cancel_event: threading.Event,
    on_log=None,
    on_process_change=None,
  ) -> ExportResult:
    part_path = target.onnx_path.parent / "scene_class_b4_fp16.engine.part"
    part_path.write_bytes(b"partial")
    if on_process_change is not None:
      on_process_change(None, part_path)
    started.set()
    assert cancel_event.wait(timeout=5.0)
    raise ExportCancelledError("cancelled")

  manager = ModelManager(
    probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"),
    export_runner=slow_export_runner,
  )
  manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  assert manager.cancel_export() is False
  assert manager.start_export_tensorrt([ModelType.SCENE_CLASS]) is True
  assert started.wait(timeout=5.0)

  assert manager.cancel_export(wait=True, timeout=5.0) is True
  state = manager.get_state()
  assert state.tensorrt.exporting is False
  assert state.tensorrt.error_message is None
  by_key = {m.type: m for m in state.models}
  assert by_key["sceneClass"].tensorrt.status == TensorRtEngineStatus.NONE
  assert not (tmp_path / "scene_class_b4_fp16.engine.part").exists()


def test_export_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  manifest = _make_manifest()
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  # No CUDA
  no_cuda = ModelManager(probe_fn=lambda: (False, None, False, None))
  no_cuda.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)
  with pytest.raises(ValueError, match="CUDA"):
    no_cuda.start_export_tensorrt()

  # CUDA without TensorRT
  no_trt = ModelManager(probe_fn=lambda: (True, "NVIDIA RTX 4090", False, None))
  no_trt.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)
  with pytest.raises(ValueError, match="TensorRT runtime is not installed"):
    no_trt.start_export_tensorrt()

  # Custom-only model type errors
  custom_file = tmp_path / "my_custom.onnx"
  custom_file.write_bytes(b"custom")
  ready = ModelManager(probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"))
  ready.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES, model_overrides={ModelType.SCENE_CLASS: custom_file})
  with pytest.raises(ValueError, match="Custom models cannot be exported"):
    ready.start_export_tensorrt([ModelType.SCENE_CLASS])
  with pytest.raises(ValueError, match="custom model"):
    ready.set_tensorrt_fp16(ModelType.SCENE_CLASS, False)
  with pytest.raises(ValueError, match="custom model"):
    ready.set_model_runtime(ModelType.SCENE_CLASS, ModelRuntime.TENSORRT)
  with pytest.raises(ValueError, match="custom model"):
    ready.delete_tensorrt_engine(ModelType.SCENE_CLASS)


def _stub_ultralytics_if_needed():
  if "ultralytics" in sys.modules:
    return
  try:
    import ultralytics  # noqa: F401
    return
  except PermissionError:
    pass

  ultralytics_mod = types.ModuleType("ultralytics")
  ultralytics_mod.YOLO = MagicMock(name="YOLO")
  engine_mod = types.ModuleType("ultralytics.engine")
  results_mod = types.ModuleType("ultralytics.engine.results")
  results_mod.Boxes = MagicMock(name="Boxes")
  utils_mod = types.ModuleType("ultralytics.utils")
  utils_mod.YAML = MagicMock(name="YAML")
  checks_mod = types.ModuleType("ultralytics.utils.checks")
  checks_mod.check_imgsz = MagicMock(side_effect=lambda x: x)
  metrics_mod = types.ModuleType("ultralytics.utils.metrics")
  metrics_mod.bbox_ioa = MagicMock(name="bbox_ioa")
  trackers_mod = types.ModuleType("ultralytics.trackers")
  basetrack_mod = types.ModuleType("ultralytics.trackers.basetrack")
  basetrack_mod.TrackState = MagicMock(name="TrackState")
  bot_sort_mod = types.ModuleType("ultralytics.trackers.bot_sort")
  bot_sort_mod.BOTSORT = type("BOTSORT", (), {"__init__": lambda self, *a, **kw: None})
  bot_sort_mod.BOTrack = type("BOTrack", (), {"__init__": lambda self, *a, **kw: None})
  byte_tracker_mod = types.ModuleType("ultralytics.trackers.byte_tracker")
  byte_tracker_mod.STrack = type("STrack", (), {})
  trackers_utils_mod = types.ModuleType("ultralytics.trackers.utils")
  trackers_utils_mod.matching = MagicMock(name="matching")
  stracks_mod = types.ModuleType("ultralytics.trackers.utils.stracks")
  stracks_mod.multi_gmc = MagicMock(name="multi_gmc")
  stracks_mod.parse_bboxes = MagicMock(name="parse_bboxes")

  for name, mod in {
    "ultralytics": ultralytics_mod,
    "ultralytics.engine": engine_mod,
    "ultralytics.engine.results": results_mod,
    "ultralytics.utils": utils_mod,
    "ultralytics.utils.checks": checks_mod,
    "ultralytics.utils.metrics": metrics_mod,
    "ultralytics.trackers": trackers_mod,
    "ultralytics.trackers.basetrack": basetrack_mod,
    "ultralytics.trackers.bot_sort": bot_sort_mod,
    "ultralytics.trackers.byte_tracker": byte_tracker_mod,
    "ultralytics.trackers.utils": trackers_utils_mod,
    "ultralytics.trackers.utils.stracks": stracks_mod,
  }.items():
    sys.modules[name] = mod


def _run_coro(coro):
  try:
    coro.send(None)
  except StopIteration as stop:
    return stop.value
  raise AssertionError("Coroutine unexpectedly yielded")


def test_tensorrt_endpoints_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  _stub_ultralytics_if_needed()
  payloads = {
    "scene_class.onnx": b"scene-1",
    "event_class.onnx": b"event-2",
    "person_detection.onnx": b"det-3",
    "person_track.onnx": b"track-4",
    "person_class.onnx": b"person-5",
    "jersey_num_region_detection.onnx": b"jdet-6",
    "jersey_num_class.onnx": b"jcls-7",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)
  for fname, content in payloads.items():
    (tmp_path / fname).write_bytes(content)
  (tmp_path / "match.mp4").write_bytes(b"fake-video")

  for env_var in (
    "INFERENCE_SCENE_CLASS_MODEL",
    "INFERENCE_EVENT_CLASS_MODEL",
    "INFERENCE_PERSON_DETECTION_MODEL",
    "INFERENCE_PERSON_TRACK_REID_MODEL",
    "INFERENCE_PERSON_CLASS_MODEL",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL",
    "INFERENCE_JERSEY_NUM_CLASS_MODEL",
  ):
    monkeypatch.delenv(env_var, raising=False)
  monkeypatch.setenv("MODEL_PATH", str(tmp_path))
  monkeypatch.setenv("VIDEO_PATH", str(tmp_path))
  monkeypatch.setenv("ENABLE_DASHBOARD", "false")

  def fake_export_runner(
    target: ExportTarget,
    *,
    fp16: bool,
    trt_env: TensorRtEnvironmentState,
    cancel_event: threading.Event,
    on_log=None,
    on_process_change=None,
  ) -> ExportResult:
    eng = _write_ready_engine(
      target.onnx_path.parent,
      model_key=target.type,
      onnx_file=target.onnx_file,
      onnx_sha256=target.onnx_sha256,
      batch_size=target.batch_size,
      fp16=fp16,
      trt_version="11.5.0.63",
      gpu_name="NVIDIA RTX 4090",
    )
    return ExportResult(
      engine_file=eng.name,
      engine_path=eng,
      engine_size=eng.stat().st_size,
      tensorrt_version="11.5.0.63",
    )

  sys.modules.pop("sportsai_app.main", None)
  import sportsai_app.main as main_mod

  main_mod.model_manager = ModelManager(
    client_factory=_mock_client_factory(payloads),
    probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"),
    export_runner=fake_export_runner,
  )
  main_mod.model_manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  try:
    # Verify registered FastAPI model route paths and methods
    registered_routes = {
      (route.path, method)
      for route in main_mod.app.routes
      for method in getattr(route, "methods", set())
    }
    assert ("/models/ensure/cancel", "POST") in registered_routes
    assert ("/models/export/tensorrt", "POST") in registered_routes
    assert ("/models/export/cancel", "POST") in registered_routes
    assert ("/models/export/logs/stream", "GET") in registered_routes
    assert ("/models/{model_type}/tensorrt/fp16", "PUT") in registered_routes
    assert ("/models/{model_type}/runtime", "PUT") in registered_routes
    assert ("/models/{model_type}/runtimes/tensorrt", "DELETE") in registered_routes

    # GET /models returns TensorRT env + per-model fields (FP32 default)
    state = main_mod.get_models()
    assert state.tensorrt.cuda_available is True
    assert state.tensorrt.tensorrt_installed is True
    assert state.tensorrt.gpu_name == "NVIDIA RTX 4090"
    assert {m.type: m for m in state.models}[ModelType.EVENT_CLASS].tensorrt.fp16 is False

    # PUT /models/{model_type}/tensorrt/fp16
    fp16_state = main_mod.set_model_tensorrt_fp16(ModelType.EVENT_CLASS, True)
    fp16_by_type = {m.type: m for m in fp16_state.models}
    assert fp16_by_type[ModelType.EVENT_CLASS].tensorrt.fp16 is True
    assert fp16_by_type[ModelType.SCENE_CLASS].tensorrt.fp16 is False

    # POST /models/export/tensorrt for a single model
    assert main_mod.export_models_tensorrt([ModelType.EVENT_CLASS]) is None
    main_mod.model_manager.wait_for_export(timeout=5.0)

    after_export = main_mod.get_models()
    ev = {m.type: m for m in after_export.models}[ModelType.EVENT_CLASS]
    assert ev.tensorrt.status == "ready"
    assert ev.tensorrt.fp16 is True
    assert ev.tensorrt.built_fp16 is True
    assert ev.active_runtime == "tensorrt"

    # PUT /models/{model_type}/runtime -> switch back to onnx
    switched = main_mod.set_model_runtime(ModelType.EVENT_CLASS, ModelRuntime.ONNX)
    ev_onnx = {m.type: m for m in switched.models}[ModelType.EVENT_CLASS]
    assert ev_onnx.preferred_runtime == "onnx"
    assert ev_onnx.active_runtime == "onnx"

    # DELETE /models/{model_type}/runtimes/tensorrt removes engine
    deleted = main_mod.delete_model_tensorrt_engine(ModelType.EVENT_CLASS)
    ev_del = {m.type: m for m in deleted.models}[ModelType.EVENT_CLASS]
    assert ev_del.tensorrt.status == "none"

    # POST /models/export/cancel returns cleanly when idle
    assert main_mod.cancel_models_tensorrt_export() is None

    # 409 guards while exporting
    video = main_mod.Video(
      is_file=True,
      url="",
      file_name="match.mp4",
      home_team="Arsenal",
      away_team="Chelsea",
    )
    with patch.object(main_mod.model_manager, "is_exporting", return_value=True):
      with pytest.raises(HTTPException) as exc_info:
        _run_coro(main_mod.analyse_video(video=video, is_adaptive=False))
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.ensure_models()
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.export_models_tensorrt()
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.set_model_tensorrt_fp16(ModelType.EVENT_CLASS, True)
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.set_model_runtime(ModelType.EVENT_CLASS, ModelRuntime.ONNX)
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.delete_model_tensorrt_engine(ModelType.EVENT_CLASS)
      assert exc_info.value.status_code == 409

    # 409 guards while video analysis is running
    main_mod.is_processing_video = True
    try:
      with pytest.raises(HTTPException) as exc_info:
        main_mod.export_models_tensorrt()
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.set_model_runtime(ModelType.EVENT_CLASS, ModelRuntime.ONNX)
      assert exc_info.value.status_code == 409

      with pytest.raises(HTTPException) as exc_info:
        main_mod.delete_model_tensorrt_engine(ModelType.EVENT_CLASS)
      assert exc_info.value.status_code == 409
    finally:
      main_mod.is_processing_video = False
  finally:
    sys.modules.pop("sportsai_app.main", None)


def test_export_log_buffer_replay_live_ansi_cap_reset_and_close():
  class _ImmediateLoop:
    def is_closed(self) -> bool:
      return False

    def call_soon_threadsafe(self, callback, *args) -> None:
      callback(*args)

  buf = ExportLogBuffer(max_lines=3)
  buf.append("\x1b[32mline-1\x1b[0m")
  buf.append("line-2")
  buf.append("line-3")
  buf.append("  \x1b[31mline-4\x1b[0m\r\n")
  buf.append("   \r\n")  # Blank lines ignored

  loop = _ImmediateLoop()
  initial, q = buf.subscribe(loop)  # type: ignore[arg-type]
  assert initial == ["line-2", "line-3", "  line-4"]

  # Append from a worker thread
  t = threading.Thread(target=lambda: buf.append("live-5"))
  t.start()
  t.join(timeout=5.0)
  assert q.get_nowait() == {"event": "log", "line": "live-5"}

  # Reset, append, and close from a worker thread
  def _worker() -> None:
    buf.reset()
    buf.append("after-reset")
    buf.close_all()

  t2 = threading.Thread(target=_worker)
  t2.start()
  t2.join(timeout=5.0)

  received = [q.get_nowait(), q.get_nowait(), q.get_nowait()]
  assert received == [
    {"event": "reset"},
    {"event": "log", "line": "after-reset"},
    None,
  ]

  # New subscriber after reset sees only post-reset lines
  initial2, q2 = buf.subscribe(loop)  # type: ignore[arg-type]
  assert initial2 == ["after-reset"]
  buf.unsubscribe(loop, q2)  # type: ignore[arg-type]
  buf.append("ignored-by-unsubscribed")
  assert q2.empty()


def test_export_logs_sse_stream_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  _stub_ultralytics_if_needed()
  payloads = {
    "scene_class.onnx": b"scene-1",
    "event_class.onnx": b"event-2",
    "person_detection.onnx": b"det-3",
    "person_track.onnx": b"track-4",
    "person_class.onnx": b"person-5",
    "jersey_num_region_detection.onnx": b"jdet-6",
    "jersey_num_class.onnx": b"jcls-7",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)
  for fname, content in payloads.items():
    (tmp_path / fname).write_bytes(content)

  monkeypatch.setenv("MODEL_PATH", str(tmp_path))
  monkeypatch.setenv("VIDEO_PATH", str(tmp_path))
  monkeypatch.setenv("ENABLE_DASHBOARD", "false")

  def logging_export_runner(
    target: ExportTarget,
    *,
    fp16: bool,
    trt_env: TensorRtEnvironmentState,
    cancel_event: threading.Event,
    on_log=None,
    on_output_line=None,
    on_process_change=None,
  ) -> ExportResult:
    if on_output_line is not None:
      on_output_line("[TRT] Building serialized network...")
    eng = _write_ready_engine(
      target.onnx_path.parent,
      model_key=target.type,
      onnx_file=target.onnx_file,
      onnx_sha256=target.onnx_sha256,
      batch_size=target.batch_size,
      fp16=fp16,
      trt_version="11.5.0.63",
      gpu_name="NVIDIA RTX 4090",
    )
    return ExportResult(
      engine_file=eng.name,
      engine_path=eng,
      engine_size=eng.stat().st_size,
      tensorrt_version="11.5.0.63",
    )

  sys.modules.pop("sportsai_app.main", None)
  import sportsai_app.main as main_mod

  main_mod.model_manager = ModelManager(
    client_factory=_mock_client_factory(payloads),
    probe_fn=lambda: (True, "NVIDIA RTX 4090", True, "11.5.0.63"),
    export_runner=logging_export_runner,
  )
  main_mod.model_manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  try:
    # Run an export first so the buffer has buffered output to replay
    assert main_mod.model_manager.start_export_tensorrt([ModelType.EVENT_CLASS]) is True
    main_mod.model_manager.wait_for_export(timeout=5.0)

    class _ImmediateLoop:
      def is_closed(self) -> bool:
        return False

      def call_soon_threadsafe(self, callback, *args) -> None:
        callback(*args)

    class FakeRequest:
      async def is_disconnected(self) -> bool:
        return False

    async def _passthrough_wait_for(coro, timeout=None):
      return await coro

    with (
      patch.object(main_mod.asyncio, "get_running_loop", return_value=_ImmediateLoop()),
      patch.object(main_mod.asyncio, "wait_for", side_effect=_passthrough_wait_for),
    ):
      response = _run_coro(main_mod.stream_export_logs(FakeRequest()))

      # Emit live line, reset, fresh line, and close sentinel before draining iterator
      main_mod.model_manager._export_log_buffer.append("live-extra-line")
      main_mod.model_manager._export_log_buffer.reset()
      main_mod.model_manager._export_log_buffer.append("fresh-run-line")
      main_mod.model_manager.close_export_log_streams()

      chunks: list[str] = []
      iterator = response.body_iterator.__aiter__()
      while True:
        try:
          chunk = _run_coro(iterator.__anext__())
        except StopAsyncIteration:
          break
        chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk)

    assert response.media_type == "text/event-stream"
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-accel-buffering") == "no"
    assert chunks[0] == "event: reset\ndata: {}\n\n"

    replayed_and_live = "".join(chunks)
    assert "==> Exporting 1 model(s) to TensorRT..." in replayed_and_live
    assert "[TRT] Building serialized network..." in replayed_and_live
    assert "==> Exported event_class_b1_fp32.engine" in replayed_and_live
    assert "==> TensorRT export completed." in replayed_and_live
    assert f"event: log\ndata: {json.dumps({'line': 'live-extra-line'})}\n\n" in chunks
    assert f"event: log\ndata: {json.dumps({'line': 'fresh-run-line'})}\n\n" in chunks
    assert chunks.count("event: reset\ndata: {}\n\n") == 2
  finally:
    sys.modules.pop("sportsai_app.main", None)
