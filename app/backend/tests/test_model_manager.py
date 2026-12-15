import hashlib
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
from sportsai_app.services.model_manager import ModelItemStatus, ModelManager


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


_MODEL_ENV_VARS = (
  "INFERENCE_SCENE_CLASS_MODEL",
  "INFERENCE_EVENT_CLASS_MODEL",
  "INFERENCE_PERSON_DETECTION_MODEL",
  "INFERENCE_PERSON_TRACK_REID_MODEL",
  "INFERENCE_PERSON_CLASS_MODEL",
  "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL",
  "INFERENCE_JERSEY_NUM_CLASS_MODEL",
)


def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
  for env_var in _MODEL_ENV_VARS:
    monkeypatch.delenv(env_var, raising=False)


def test_uninitialised_manager_raises_on_inspect_and_ensure():
  manager = ModelManager()
  with pytest.raises(RuntimeError, match="initialised"):
    manager.inspect()
  with pytest.raises(RuntimeError, match="initialised"):
    manager.start_ensure()


def test_inspect_statuses_and_verified_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "scene_class.onnx": b"scene-bytes",
    "event_class.onnx": b"event-bytes",
  }
  manifest = _make_manifest(payloads)
  load_manifest_calls = 0

  def tracking_load_manifest():
    nonlocal load_manifest_calls
    load_manifest_calls += 1
    return manifest

  monkeypatch.setattr(mm_module, "load_manifest", tracking_load_manifest)

  (tmp_path / "scene_class.onnx").write_bytes(payloads["scene_class.onnx"])
  (tmp_path / "event_class.onnx").write_bytes(b"X" * len(payloads["event_class.onnx"]))
  custom_ok = tmp_path / "person_detection_b16_fp16.engine"
  custom_ok.write_bytes(b"trt-engine")
  custom_missing = tmp_path / "missing_custom.engine"

  hash_calls: list[Path] = []
  real_sha256 = mm_module.compute_sha256

  def tracking_sha256(path: Path) -> str:
    hash_calls.append(path)
    return real_sha256(path)

  monkeypatch.setattr(mm_module, "compute_sha256", tracking_sha256)

  manager = ModelManager()
  # Constructor must remain lightweight (no manifest loading)
  assert load_manifest_calls == 0
  assert manager.model_paths == {}
  assert manager.model_thresholds == {}

  manager.initialise(
    models_dir=tmp_path,
    batch_sizes=_TEST_BATCH_SIZES,
    model_overrides={
      mm_module.ModelType.PERSON_DETECTION: custom_ok,
      mm_module.ModelType.PERSON_TRACK: custom_missing,
    },
  )
  assert load_manifest_calls == 1
  assert manager.model_paths[mm_module.ModelType.SCENE_CLASS] == (tmp_path / "scene_class.onnx").resolve()
  assert manager.model_paths[mm_module.ModelType.PERSON_DETECTION] == custom_ok.resolve()
  assert mm_module.ModelType.SCENE_CLASS in manager.model_thresholds

  state = manager.inspect(force=False)
  assert load_manifest_calls == 1
  by_key = {m.type: m for m in state.models}

  assert state.all_ready is False
  assert by_key["sceneClass"].status == ModelItemStatus.VALID
  assert by_key["eventClass"].status == ModelItemStatus.INVALID
  assert by_key["personDetection"].status == ModelItemStatus.CUSTOM_OK
  assert by_key["personTrack"].status == ModelItemStatus.CUSTOM_MISSING
  assert by_key["personClass"].status == ModelItemStatus.MISSING
  assert tmp_path / "scene_class.onnx" in hash_calls

  # Second inspect(force=False) uses verified cache for unchanged valid file
  hash_calls.clear()
  manager.inspect(force=False)
  assert tmp_path / "scene_class.onnx" not in hash_calls

  # inspect(force=True) bypasses cache and re-hashes
  hash_calls.clear()
  manager.inspect(force=True)
  assert tmp_path / "scene_class.onnx" in hash_calls


def test_start_ensure_downloads_missing_and_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "scene_class.onnx": b"scene-123",
    "event_class.onnx": b"event-456",
    "person_detection.onnx": b"det-789",
    "person_track.onnx": b"track-abc",
    "person_class.onnx": b"person-def",
    "jersey_num_region_detection.onnx": b"jersey-det",
    "jersey_num_class.onnx": b"jersey-cls",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  # Pre-populate one valid, one invalid, one custom
  (tmp_path / "scene_class.onnx").write_bytes(payloads["scene_class.onnx"])
  (tmp_path / "event_class.onnx").write_bytes(b"corrupt")
  custom_engine = tmp_path / "person_detection_b16_fp16.engine"
  custom_engine.write_bytes(b"engine")

  manager = ModelManager(client_factory=_mock_client_factory(payloads))
  manager.initialise(
    models_dir=tmp_path,
    batch_sizes=_TEST_BATCH_SIZES,
    model_overrides={mm_module.ModelType.PERSON_DETECTION: custom_engine},
  )

  # Cancelling when idle returns False and must not affect the next download
  assert manager.cancel_ensure() is False

  assert manager.start_ensure() is True
  manager.wait_for_download(timeout=5.0)

  state = manager.get_state()
  assert state.downloading is False
  assert state.all_ready is True
  assert state.error_message is None
  by_key = {m.type: m for m in state.models}
  assert by_key["sceneClass"].status == ModelItemStatus.VALID
  assert by_key["eventClass"].status == ModelItemStatus.VALID
  assert by_key["personDetection"].status == ModelItemStatus.CUSTOM_OK
  assert (tmp_path / "event_class.onnx").read_bytes() == payloads["event_class.onnx"]
  assert (tmp_path / "jersey_num_class.onnx").read_bytes() == payloads["jersey_num_class.onnx"]


def test_start_ensure_checksum_mismatch_sets_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "scene_class.onnx": b"expected-scene-bytes",
    "event_class.onnx": b"event-ok",
    "person_detection.onnx": b"det-ok",
    "person_track.onnx": b"track-ok",
    "person_class.onnx": b"person-ok",
    "jersey_num_region_detection.onnx": b"jdet-ok",
    "jersey_num_class.onnx": b"jcls-ok",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  # Tampered scene_class causes SHA-256 mismatch while other models download cleanly
  served = dict(payloads)
  served["scene_class.onnx"] = b"tampered-scene-bytes"

  manager = ModelManager(client_factory=_mock_client_factory(served))
  manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  assert manager.start_ensure() is True
  manager.wait_for_download(timeout=5.0)

  state = manager.get_state()
  by_key = {m.type: m for m in state.models}
  assert state.downloading is False
  assert state.all_ready is False
  assert by_key["sceneClass"].status == ModelItemStatus.ERROR
  assert by_key["eventClass"].status == ModelItemStatus.VALID
  assert not (tmp_path / "scene_class.onnx").exists()
  assert not (tmp_path / "scene_class.onnx.part").exists()


def test_cancel_download_aborts_and_allows_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payload = b"x" * (2 * 1024 * 1024)  # 2 MiB -> multiple chunks
  payloads = {
    "scene_class.onnx": payload,
    "event_class.onnx": b"event-ok",
    "person_detection.onnx": b"det-ok",
    "person_track.onnx": b"track-ok",
    "person_class.onnx": b"person-ok",
    "jersey_num_region_detection.onnx": b"jdet-ok",
    "jersey_num_class.onnx": b"jcls-ok",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(mm_module, "load_manifest", lambda: manifest)

  started_streaming = threading.Event()
  allow_next_chunk = threading.Event()
  first_attempt = True

  class SlowStream(httpx.SyncByteStream):
    def __iter__(self):
      yield payload[: 1024 * 1024]
      started_streaming.set()
      allow_next_chunk.wait(timeout=5.0)
      yield payload[1024 * 1024 :]

  def factory() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
      nonlocal first_attempt
      file_name = request.url.path.rsplit("/", 1)[-1]
      if file_name == "scene_class.onnx" and first_attempt:
        first_attempt = False
        return httpx.Response(
          200,
          headers={"content-length": str(len(payload))},
          stream=SlowStream(),
          request=request,
        )
      data = payloads[file_name]
      return httpx.Response(
        200,
        headers={"content-length": str(len(data))},
        content=data,
        request=request,
      )

    return httpx.Client(transport=httpx.MockTransport(handler))

  manager = ModelManager(client_factory=factory)
  manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  assert manager.start_ensure() is True
  assert started_streaming.wait(timeout=5.0)

  assert manager.cancel_ensure() is True
  allow_next_chunk.set()
  manager.wait_for_download(timeout=5.0)

  state = manager.get_state()
  by_key = {m.type: m for m in state.models}
  assert state.downloading is False
  assert by_key["sceneClass"].status == ModelItemStatus.MISSING
  assert not (tmp_path / "scene_class.onnx").exists()
  assert not (tmp_path / "scene_class.onnx.part").exists()

  # A subsequent start_ensure() must succeed with a fresh cancel event
  assert manager.start_ensure() is True
  manager.wait_for_download(timeout=5.0)
  assert manager.get_state().all_ready is True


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


def test_models_endpoints_and_analyse_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
  _clear_model_env(monkeypatch)
  monkeypatch.setenv("MODEL_PATH", str(tmp_path))
  monkeypatch.setenv("VIDEO_PATH", str(tmp_path))
  monkeypatch.setenv("ENABLE_DASHBOARD", "false")
  (tmp_path / "match.mp4").write_bytes(b"fake-video")

  sys.modules.pop("sportsai_app.main", None)
  import sportsai_app.main as main_mod

  main_mod.model_manager = ModelManager(client_factory=_mock_client_factory(payloads))
  main_mod.model_manager.initialise(models_dir=tmp_path, batch_sizes=_TEST_BATCH_SIZES)

  try:
    # GET /models -> missing models, all_ready=False
    body = main_mod.get_models()
    assert isinstance(body, main_mod.ModelsStateResponse)
    assert body.all_ready is False
    assert len(body.models) == 7

    # POST /video/analyse is blocked with 503 when models are missing
    video = main_mod.Video(
      is_file=True,
      url="",
      file_name="match.mp4",
      home_team="Arsenal",
      away_team="Chelsea",
    )
    with pytest.raises(HTTPException) as exc_info:
      _run_coro(main_mod.analyse_video(video=video, is_adaptive=False))
    assert exc_info.value.status_code == 503

    # POST /models/ensure -> downloads all models
    assert main_mod.ensure_models() is None
    main_mod.model_manager.wait_for_download(timeout=5.0)

    # POST /models/check?force=true -> all_ready=True
    check_body = main_mod.check_models(force=True)
    assert isinstance(check_body, main_mod.ModelsStateResponse)
    assert check_body.all_ready is True

    # POST /models/ensure/cancel returns cleanly when idle
    assert main_mod.cancel_models_download() is None
    assert main_mod.get_models().downloading is False

    # POST /video/analyse returns 409 while downloading
    with patch.object(main_mod.model_manager, "is_downloading", return_value=True):
      with pytest.raises(HTTPException) as exc_info:
        _run_coro(main_mod.analyse_video(video=video, is_adaptive=False))
      assert exc_info.value.status_code == 409

    # POST /models/ensure returns 409 while video analysis is running
    main_mod.is_processing_video = True
    try:
      with pytest.raises(HTTPException) as exc_info:
        main_mod.ensure_models()
      assert exc_info.value.status_code == 409
    finally:
      main_mod.is_processing_video = False
  finally:
    sys.modules.pop("sportsai_app.main", None)
