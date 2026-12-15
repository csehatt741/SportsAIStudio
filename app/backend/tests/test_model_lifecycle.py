import sys
import threading
import types
from unittest.mock import MagicMock, patch

import pytest


def _stub_ultralytics_if_needed():
  """Allow importing modules in environments where ultralytics cannot inspect a parent git worktree."""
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


_stub_ultralytics_if_needed()

from sportsai_app.inference.onnx_inference_model import ONNXInferenceModel
from sportsai_app.person_tracker import PersonReIDEncoder, PersonTracker, _OnnxReIDBackend, _TensorRTReIDBackend


def test_onnx_inference_model_close_releases_session():
  model = object.__new__(ONNXInferenceModel)
  model.session = MagicMock()

  model.close()
  assert model.session is None

  # Idempotent
  model.close()
  assert model.session is None


def test_tensorrt_inference_model_close_synchronizes_and_releases_resources():
  trt_stub = types.ModuleType("tensorrt")
  with patch.dict(sys.modules, {"tensorrt": trt_stub}):
    from sportsai_app.inference.tensorrt_inference_model import TensorRTInferenceModel

    model = object.__new__(TensorRTInferenceModel)
    stream = MagicMock()
    model.logger = MagicMock()
    model.runtime = MagicMock()
    model.engine = MagicMock()
    model.context = MagicMock()
    model.stream = stream

    model.close()

    stream.synchronize.assert_called_once()
    assert model.context is None
    assert model.engine is None
    assert model.runtime is None
    assert model.logger is None
    assert model.stream is None

    # Idempotent
    model.close()
    stream.synchronize.assert_called_once()


def test_reid_backends_and_encoder_close():
  onnx_backend = object.__new__(_OnnxReIDBackend)
  onnx_backend.session = MagicMock()
  onnx_backend.close()
  assert onnx_backend.session is None

  trt_backend = object.__new__(_TensorRTReIDBackend)
  trt_backend.logger = MagicMock()
  trt_backend.runtime = MagicMock()
  trt_backend.engine = MagicMock()
  trt_backend.context = MagicMock()
  trt_backend.close()
  assert trt_backend.context is None
  assert trt_backend.engine is None
  assert trt_backend.runtime is None
  assert trt_backend.logger is None

  encoder = object.__new__(PersonReIDEncoder)
  stream = MagicMock()
  backend = MagicMock()
  encoder.stream = stream
  encoder.backend = backend

  encoder.close()
  stream.synchronize.assert_called_once()
  backend.close.assert_called_once()
  assert encoder.backend is None
  assert encoder.stream is None

  # Idempotent
  encoder.close()
  stream.synchronize.assert_called_once()
  backend.close.assert_called_once()


def test_person_tracker_close_shuts_down_executors_and_encoder():
  tracker = object.__new__(PersonTracker)
  cam_exec = MagicMock()
  app_exec = MagicMock()
  encoder = MagicMock()
  tracker._camera_motion_executor = cam_exec
  tracker._appearance_executor = app_exec
  tracker.encoder = encoder

  tracker.close()

  cam_exec.shutdown.assert_called_once_with(wait=True)
  app_exec.shutdown.assert_called_once_with(wait=True)
  encoder.close.assert_called_once()
  assert tracker._camera_motion_executor is None
  assert tracker._appearance_executor is None
  assert tracker.encoder is None

  # Idempotent
  tracker.close()
  cam_exec.shutdown.assert_called_once()
  app_exec.shutdown.assert_called_once()
  encoder.close.assert_called_once()


@pytest.fixture
def main_module(monkeypatch):
  env_vars = {
    "VIDEO_PATH": "./videos",
    "VIDEO_DETECTIONS_PATH": "./detections",
    "CLIENT_ADDRESS": "http://localhost:5173",
    "COOKIE_FILE": "",
    "INFERENCE_SUPPORTED_VIDEO_SIZES": "1920x1080",
    "INFERENCE_SCENE_CLASS_QUEUE_SIZE": "10",
    "INFERENCE_SCENE_CLASS_QUEUE_BATCH_SIZE": "16",
    "INFERENCE_SCENE_CLASS_BATCH_SIZE": "4",
    "INFERENCE_SCENE_CLASS_SAMPLE_FPS": "6",
    "INFERENCE_SCENE_CLASS_OVERLAP": "2",
    "INFERENCE_SCENE_CLASS_MODEL": "scene_class.onnx",
    "INFERENCE_SCENE_CLASS_SCENE_MIN_CONFIDENCE": "0.5",
    "INFERENCE_SCENE_CLASS_CUT_MIN_CONFIDENCE": "0.5",
    "INFERENCE_EVENT_CLASS_QUEUE_SIZE": "10",
    "INFERENCE_EVENT_CLASS_QUEUE_BATCH_SIZE": "16",
    "INFERENCE_EVENT_CLASS_BATCH_SIZE": "1",
    "INFERENCE_EVENT_CLASS_SAMPLE_FPS": "3",
    "INFERENCE_EVENT_CLASS_MARGINS": "8",
    "INFERENCE_EVENT_CLASS_MODEL": "event_class.onnx",
    "INFERENCE_EVENT_CLASS_SCORING_NMS_RADIUS": "4",
    "INFERENCE_PERSON_DETECTION_QUEUE_SIZE": "50",
    "INFERENCE_PERSON_DETECTION_BATCH_SIZE": "16",
    "INFERENCE_PERSON_DETECTION_HALF_IMAGE_SIZE": "True",
    "INFERENCE_PERSON_DETECTION_MODEL": "person_detection.onnx",
    "INFERENCE_PERSON_DETECTION_MODEL_HALF_PRECISION": "True",
    "INFERENCE_PERSON_DETECTION_MIN_CONFIDENCE": "0.1",
    "INFERENCE_PERSON_DETECTION_MAX_IOU": "0.5",
    "INFERENCE_PERSON_DETECTION_MAX_DETECTIONS": "30",
    "INFERENCE_PERSON_TRACK_QUEUE_SIZE": "10",
    "INFERENCE_PERSON_TRACK_BATCH_SIZE": "16",
    "INFERENCE_PERSON_TRACK_REID_MODEL": "person_track.onnx",
    "INFERENCE_PERSON_CLASS_QUEUE_SIZE": "10",
    "INFERENCE_PERSON_CLASS_BATCH_SIZE": "16",
    "INFERENCE_PERSON_CLASS_MODEL": "person_class.onnx",
    "INFERENCE_PERSON_CLASS_TYPE_MIN_CONFIDENCE": "0.1",
    "INFERENCE_PERSON_CLASS_SIDE_MIN_CONFIDENCE": "0.1",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_QUEUE_SIZE": "10",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_BATCH_SIZE": "16",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL": "jersey_num_region_detection.onnx",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL_HALF_PRECISION": "True",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MIN_CONFIDENCE": "0.5",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MAX_IOU": "0.5",
    "INFERENCE_JERSEY_NUM_REGION_DETECTION_MIN_SIZE": "10,10",
    "INFERENCE_JERSEY_NUM_CLASS_QUEUE_SIZE": "10",
    "INFERENCE_JERSEY_NUM_CLASS_BATCH_SIZE": "16",
    "INFERENCE_JERSEY_NUM_CLASS_MIN_CLASS_RESULTS": "0",
    "INFERENCE_JERSEY_NUM_CLASS_MODEL": "jersey_num_class.onnx",
    "INFERENCE_JERSEY_NUM_CLASS_DIGIT_10_MIN_CONFIDENCE": "0.1",
    "INFERENCE_JERSEY_NUM_CLASS_DIGIT_1_MIN_CONFIDENCE": "0.1",
    "INFERENCE_JERSEY_NUM_CLASS_DIGIT_LENGTH_MIN_CONFIDENCE": "0.1",
    "INFERENCE_JERSEY_NUM_CLASS_MIN_CONFIDENCE": "0.5",
    "INFERENCE_PROCESS_DETECTIONS_QUEUE_SIZE": "10",
    "INFERENCE_SAVE_DETECTED_PERSON_INFO_PATH": "./person_info",
    "INFERENCE_SAVED_IMAGES": "10",
    "INFERENCE_SAVE_IMAGES_PATH": "./saved_images",
  }
  for k, v in env_vars.items():
    monkeypatch.setenv(k, v)

  from sportsai_model.manifest import ModelType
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

  fake_thresholds = {
    ModelType.SCENE_CLASS: {
      SCENE_CLASS_OUTPUT_SCENE: [0.5],
      SCENE_CLASS_OUTPUT_CUT: [0.5],
    },
    ModelType.EVENT_CLASS: {
      EVENT_CLASS_OUTPUT_REPLAY: 0.5,
      EVENT_CLASS_OUTPUT_SCORING: 0.5,
    },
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

  sys.modules.pop("sportsai_app.main", None)

  with patch("sportsai_app.services.model_manager.ModelManager._load_model_thresholds", return_value=fake_thresholds):
    import sportsai_app.main as main_mod

  yield main_mod

  main_mod.unload_models()
  sys.modules.pop("sportsai_app.main", None)


def test_models_not_loaded_on_startup(main_module):
  assert main_module.person_detection_model is None
  assert main_module.jersey_num_region_detection_model is None
  assert main_module.scene_class_model is None
  assert main_module.event_class_model is None
  assert main_module.person_class_model is None
  assert main_module.jersey_num_class_model is None
  assert main_module.person_tracker is None


def test_load_and_unload_models_lifecycle(main_module):
  yolo_models = [MagicMock(name="person_det"), MagicMock(name="jersey_det")]
  inf_models = [
    MagicMock(name="scene"),
    MagicMock(name="event"),
    MagicMock(name="person"),
    MagicMock(name="jersey_num"),
  ]
  tracker = MagicMock(name="tracker")

  with (
    patch.object(main_module, "YoloDetector", side_effect=yolo_models),
    patch.object(main_module, "create_inference_model", side_effect=inf_models),
    patch.object(main_module, "create_person_tracker", return_value=tracker),
    patch.object(main_module.torch.cuda, "is_available", return_value=True),
    patch.object(main_module.torch.cuda, "empty_cache") as empty_cache,
  ):
    main_module.load_models()

    assert main_module.person_detection_model is yolo_models[0]
    assert main_module.jersey_num_region_detection_model is yolo_models[1]
    assert main_module.scene_class_model is inf_models[0]
    assert main_module.event_class_model is inf_models[1]
    assert main_module.person_class_model is inf_models[2]
    assert main_module.jersey_num_class_model is inf_models[3]
    assert main_module.person_tracker is tracker

    main_module.person_ids_by_track_id[1] = 42

    main_module.unload_models()

    for m in yolo_models:
      m.close.assert_called_once()
    for m in inf_models:
      m.close.assert_called_once()
    tracker.close.assert_called_once()
    empty_cache.assert_called_once()
    assert main_module.person_ids_by_track_id == {}
    assert main_module.person_detection_model is None
    assert main_module.jersey_num_region_detection_model is None
    assert main_module.scene_class_model is None
    assert main_module.event_class_model is None
    assert main_module.person_class_model is None
    assert main_module.jersey_num_class_model is None
    assert main_module.person_tracker is None

    # Second unload is a no-op
    main_module.unload_models()
    empty_cache.assert_called_once()


def test_load_models_rolls_back_on_partial_failure(main_module):
  scene_model = MagicMock(name="scene")
  event_model = MagicMock(name="event")
  person_det_model = MagicMock(name="person_det")
  tracker = MagicMock(name="tracker")

  def failing_create_inference_model(path):
    if path == main_module.SCENE_CLASS_MODEL:
      return scene_model
    if path == main_module.EVENT_CLASS_MODEL:
      return event_model
    raise RuntimeError("boom")

  with (
    patch.object(main_module, "YoloDetector", return_value=person_det_model),
    patch.object(main_module, "create_person_tracker", return_value=tracker),
    patch.object(main_module, "create_inference_model", side_effect=failing_create_inference_model),
    pytest.raises(RuntimeError, match="boom"),
  ):
    main_module.load_models()

  scene_model.close.assert_called_once()
  event_model.close.assert_called_once()
  person_det_model.close.assert_called_once()
  tracker.close.assert_called_once()
  assert main_module.person_detection_model is None
  assert main_module.jersey_num_region_detection_model is None
  assert main_module.scene_class_model is None
  assert main_module.event_class_model is None
  assert main_module.person_class_model is None
  assert main_module.jersey_num_class_model is None
  assert main_module.person_tracker is None


def test_process_detections_worker_sets_finished_event(main_module, tmp_path):
  provider = MagicMock()
  provider.get_last_detected_frame.return_value = None
  main_module.analysis_video_detections_provider = provider
  main_module.video_analysis_finished_event.clear()
  main_module.process_detections_queue.put(None)

  main_module.process_detections_worker(tmp_path / "test.jsonl")

  assert main_module.video_analysis_finished_event.is_set()


def test_video_analysis_cleanup_worker_joins_threads_and_unloads_models(main_module):
  worker_finished = threading.Event()

  def worker():
    worker_finished.set()

  worker_thread = threading.Thread(target=worker)
  worker_thread.start()

  main_module.analyse_video_threads = [worker_thread]
  main_module.is_processing_video = True
  main_module.video_analysis_finished_event.set()
  main_module.video_analysis_stop_event.set()
  main_module.video_analysis_stopped_event.clear()

  with patch.object(main_module, "unload_models") as unload_mock:
    main_module.video_analysis_cleanup_worker()

  assert worker_finished.is_set()
  assert not worker_thread.is_alive()
  unload_mock.assert_called_once()
  assert not main_module.video_analysis_finished_event.is_set()
  assert not main_module.video_analysis_stop_event.is_set()
  assert main_module.is_processing_video is False
  assert main_module.video_analysis_stopped_event.is_set()


def test_stop_video_analysis_waits_for_cleanup(main_module):
  main_module.is_processing_video = True
  main_module.video_analysis_stop_event.clear()
  main_module.video_analysis_stopped_event.clear()

  def fake_cleanup():
    assert main_module.video_analysis_stop_event.wait(timeout=2)
    main_module.is_processing_video = False
    main_module.video_analysis_stop_event.clear()
    main_module.video_analysis_stopped_event.set()

  async def fake_to_thread(func, *args, **kwargs):
    assert callable(func)
    return func(*args, **kwargs)

  cleanup_thread = threading.Thread(target=fake_cleanup)
  cleanup_thread.start()

  with patch.object(main_module.asyncio, "to_thread", side_effect=fake_to_thread):
    coro = main_module.stop_video_analysis()
    try:
      coro.send(None)
    except StopIteration:
      pass

  cleanup_thread.join(timeout=2)

  assert not main_module.is_processing_video
  assert not main_module.video_analysis_stop_event.is_set()


def test_load_model_thresholds_returns_manifest_thresholds():
  from sportsai_app.services.model_manager import ModelManager
  from sportsai_model.manifest import ModelType, load_manifest

  thresholds = ModelManager._load_model_thresholds(load_manifest())

  assert ModelType.SCENE_CLASS in thresholds
  assert ModelType.EVENT_CLASS in thresholds
  assert ModelType.PERSON_CLASS in thresholds
  assert ModelType.JERSEY_NUM_CLASS in thresholds
  assert ModelType.PERSON_DETECTION not in thresholds


def test_resolve_model_paths_uses_overrides_and_manifest_defaults(tmp_path):
  from sportsai_app.services.model_manager import ModelManager
  from sportsai_model.manifest import ModelType, load_manifest

  custom_path = tmp_path / "custom_person.engine"
  resolved = ModelManager._resolve_model_paths(
    tmp_path,
    overrides={ModelType.PERSON_DETECTION: custom_path},
    manifest=load_manifest(),
  )

  assert resolved[ModelType.SCENE_CLASS] == (tmp_path / "scene_class.onnx").resolve()
  assert resolved[ModelType.PERSON_DETECTION] == custom_path.resolve()
  assert len(resolved) == len(ModelType)
