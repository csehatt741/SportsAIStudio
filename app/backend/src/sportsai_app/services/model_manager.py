from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from enum import StrEnum
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sportsai_model.manifest import Manifest, ModelType, load_manifest
from sportsai_model.types import HeadThresholds

from sportsai_app.services.tensorrt_manager import (
  ExportCancelledError,
  ExportLogBuffer,
  ExportResult,
  ExportTarget,
  ModelTensorRtState,
  TensorRtEngineStatus,
  TensorRtEnvironmentState,
  create_empty_model_tensorrt_state,
  create_initial_tensorrt_state,
  delete_engines_for_model,
  inspect_tensorrt_engine,
  is_managed_engine_path,
  kill_process_tree,
  probe_tensorrt_environment,
  run_export_subprocess,
)

type ModelThresholds = dict[ModelType, dict[str, HeadThresholds]]
type ProbeFn = Callable[[], tuple[bool, str | None, bool, str | None]]
type ExportRunner = Callable[..., ExportResult]

CHUNK_SIZE = 1024 * 1024  # 1 MiB
PROGRESS_INTERVAL_SECONDS = 1
MODEL_SETTINGS_FILENAME = "model-settings.json"


class DownloadCancelledError(RuntimeError):
  pass


class ModelRuntime(StrEnum):
  ONNX = "onnx"
  TENSORRT = "tensorrt"


class ActiveModelRuntime(StrEnum):
  ONNX = "onnx"
  TENSORRT = "tensorrt"
  CUSTOM = "custom"


class ModelSettings(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  tensorrt_fp16: dict[ModelType, bool] = Field(default_factory=dict, alias="tensorRtFp16")
  model_runtimes: dict[ModelType, ModelRuntime] = Field(default_factory=dict, alias="modelRuntimes")


class ModelItemStatus(StrEnum):
  VALID = "valid"
  MISSING = "missing"
  INVALID = "invalid"
  DOWNLOADING = "downloading"
  VERIFYING = "verifying"
  CUSTOM_OK = "custom-ok"
  CUSTOM_MISSING = "custom-missing"
  ERROR = "error"


@dataclass(frozen=True)
class _VerifiedCacheEntry:
  resolved_path: str
  size: int
  mtime_ns: int
  sha256: str


@dataclass
class ModelItemState:
  type: ModelType
  file_name: str
  resolved_path: str
  expected_size: int | None
  downloaded_bytes: int | None
  percent: float | None
  is_custom: bool
  status: ModelItemStatus
  preferred_runtime: ModelRuntime
  active_runtime: ActiveModelRuntime
  tensorrt: ModelTensorRtState
  error_message: str | None = None


@dataclass
class ModelsState:
  manifest_version: str | None
  manifest_tag: str | None
  checking: bool
  downloading: bool
  all_ready: bool
  models: list[ModelItemState]
  tensorrt: TensorRtEnvironmentState
  error_message: str | None = None


def get_model_settings_path(models_dir: Path) -> Path:
  return models_dir / MODEL_SETTINGS_FILENAME


def read_model_settings(models_dir: Path) -> ModelSettings:
  settings_path = get_model_settings_path(models_dir)
  if not settings_path.is_file():
    return ModelSettings()

  try:
    return ModelSettings.model_validate_json(settings_path.read_text(encoding="utf-8"))
  except (OSError, ValidationError):
    return ModelSettings()


def write_model_settings(models_dir: Path, settings: ModelSettings) -> None:
  models_dir.mkdir(parents=True, exist_ok=True)
  settings_path = get_model_settings_path(models_dir)
  tmp_path = settings_path.with_name(f"{settings_path.name}.tmp")
  try:
    tmp_path.write_text(settings.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, settings_path)
  except BaseException:
    tmp_path.unlink(missing_ok=True)
    raise


def compute_sha256(file_path: Path) -> str:
  digest = hashlib.sha256()
  with file_path.open("rb") as f:
    while chunk := f.read(CHUNK_SIZE):
      digest.update(chunk)
  return digest.hexdigest()


class ModelManager:
  def __init__(
    self,
    *,
    client_factory: Callable[[], httpx.Client] | None = None,
    on_log: Callable[[str], None] | None = None,
    probe_fn: ProbeFn | None = None,
    export_runner: ExportRunner | None = None,
  ) -> None:
    self._client_factory = client_factory or self._default_http_client_factory
    self._on_log = on_log
    self._probe_fn = probe_fn or probe_tensorrt_environment
    self._export_runner = export_runner or run_export_subprocess
    self._lock = threading.RLock()
    self._inspect_lock = threading.Lock()
    self._probe_lock = threading.Lock()
    self._verified_cache: dict[ModelType, _VerifiedCacheEntry] = {}
    self._initialised = False
    self._inspected = False
    self._download_thread: threading.Thread | None = None
    self._cancel_ensure_event: threading.Event | None = None
    self._export_thread: threading.Thread | None = None
    self._cancel_export_event: threading.Event | None = None
    self._active_export_process: subprocess.Popen[str] | None = None
    self._active_export_part_path: Path | None = None
    self._export_log_buffer = ExportLogBuffer()
    self._models_dir: Path | None = None
    self._manifest: Manifest | None = None
    self._base_model_paths: dict[ModelType, Path] = {}
    self._seeded_engine_paths: dict[ModelType, Path] = {}
    self._batch_sizes: dict[ModelType, int] = {}
    self._settings = ModelSettings()
    self._trt_env = create_initial_tensorrt_state()
    self._model_thresholds: ModelThresholds = {}
    self._state = ModelsState(
      manifest_version=None,
      manifest_tag=None,
      checking=False,
      downloading=False,
      all_ready=False,
      models=[],
      tensorrt=replace(self._trt_env),
      error_message=None,
    )

  def initialise(
    self,
    models_dir: Path,
    batch_sizes: dict[ModelType, int],
    model_overrides: dict[ModelType, Path | None] | None = None,
  ) -> None:
    resolved_models_dir = models_dir.resolve()
    manifest = load_manifest()
    settings = read_model_settings(resolved_models_dir)

    effective_overrides: dict[ModelType, Path | None] = {}
    seeded_engine_paths: dict[ModelType, Path] = {}
    for model_type in ModelType:
      override_path = model_overrides.get(model_type) if model_overrides is not None else None

      if override_path is not None and is_managed_engine_path(override_path, resolved_models_dir, model_type, manifest.models[model_type].file):
        effective_overrides[model_type] = None
        seeded_engine_paths[model_type] = override_path.resolve()
        settings.model_runtimes[model_type] = ModelRuntime.TENSORRT
      else:
        effective_overrides[model_type] = override_path

    base_model_paths = self._resolve_model_paths(
      models_dir=resolved_models_dir,
      overrides=effective_overrides,
      manifest=manifest,
    )
    resolved_batch_sizes: dict[ModelType, int] = {}
    for model_type in ModelType:
      size = int(batch_sizes[model_type])
      if size < 1:
        raise ValueError(f"Batch size for '{model_type}' must be at least 1, got {size}")
      resolved_batch_sizes[model_type] = size

    model_thresholds = self._load_model_thresholds(manifest=manifest)
    trt_env = create_initial_tensorrt_state()

    with self._lock:
      self._models_dir = resolved_models_dir
      self._manifest = manifest
      self._base_model_paths = base_model_paths
      self._seeded_engine_paths = seeded_engine_paths
      self._batch_sizes = resolved_batch_sizes
      self._settings = settings
      self._trt_env = trt_env
      self._model_thresholds = model_thresholds
      self._verified_cache.clear()
      self._inspected = False
      self._initialised = True
      self._state = ModelsState(
        manifest_version=None,
        manifest_tag=None,
        checking=False,
        downloading=False,
        all_ready=False,
        models=[],
        tensorrt=replace(trt_env),
        error_message=None,
      )

  def get_state(self, *, ensure_inspected: bool = False) -> ModelsState:
    with self._lock:
      needs_inspect = (
        ensure_inspected
        and not self._inspected
        and not self._state.checking
        and not self._state.downloading
        and not self._state.tensorrt.exporting
      )
    if needs_inspect:
      return self.inspect(force=False)
    return self._snapshot()

  def is_downloading(self) -> bool:
    with self._lock:
      return self._state.downloading

  def is_exporting(self) -> bool:
    with self._lock:
      return self._state.tensorrt.exporting

  def is_busy(self) -> bool:
    with self._lock:
      return (
        self._state.checking
        or self._state.downloading
        or self._state.tensorrt.probing
        or self._state.tensorrt.exporting
      )

  def are_all_models_ready(self) -> bool:
    with self._lock:
      return self._state.all_ready

  def probe_tensorrt(self, force: bool = False) -> TensorRtEnvironmentState:
    self._ensure_initialised()

    with self._probe_lock:
      with self._lock:
        if self._trt_env.probed and not force:
          return replace(self._trt_env)
        self._trt_env = replace(self._trt_env, probing=True, error_message=None)
        self._state = replace(self._state, tensorrt=replace(self._trt_env))

      try:
        cuda_available, gpu_name, tensorrt_installed, tensorrt_version = self._probe_fn()
        with self._lock:
          self._trt_env = replace(
            self._trt_env,
            probed=True,
            probing=False,
            cuda_available=bool(cuda_available),
            gpu_name=gpu_name,
            tensorrt_installed=bool(tensorrt_installed),
            tensorrt_version=tensorrt_version,
            error_message=None,
          )
          self._sync_models_with_trt_env_unlocked()
          return replace(self._trt_env)
      except Exception as exc:
        with self._lock:
          self._trt_env = replace(
            self._trt_env,
            probed=True,
            probing=False,
            cuda_available=False,
            gpu_name=None,
            tensorrt_installed=False,
            tensorrt_version=None,
            error_message=f"TensorRT probe failed: {exc}",
          )
          self._sync_models_with_trt_env_unlocked()
          return replace(self._trt_env)

  def inspect(self, force: bool = False) -> ModelsState:
    self._ensure_initialised()

    with self._lock:
      if self._state.downloading or self._state.tensorrt.exporting:
        return self._snapshot()
      needs_probe = force or not self._trt_env.probed

    if needs_probe:
      self.probe_tensorrt(force=force)

    with self._inspect_lock:
      with self._lock:
        if self._state.downloading or self._state.tensorrt.exporting:
          return self._snapshot()
        if force:
          self._verified_cache.clear()

      return self._run_inspect(force=force, allow_during_busy=False)

  def start_ensure(self) -> bool:
    self._ensure_initialised()

    with self._lock:
      assert self._manifest is not None
      if self._state.downloading or self._state.tensorrt.exporting:
        return False

      cancel_event = threading.Event()
      self._cancel_ensure_event = cancel_event
      self._state = ModelsState(
        manifest_version=self._state.manifest_version,
        manifest_tag=self._state.manifest_tag,
        checking=self._state.checking,
        downloading=True,
        all_ready=self._state.all_ready,
        models=[self._clone_item(m) for m in self._state.models],
        tensorrt=replace(self._trt_env),
        error_message=None,
      )

      worker = threading.Thread(
        target=self._run_ensure_worker,
        args=(cancel_event,),
        daemon=True,
        name="model_ensure_worker",
      )
      self._download_thread = worker
      worker.start()
      return True

  def cancel_ensure(self, *, wait: bool = False, timeout: float | None = None) -> bool:
    with self._lock:
      cancel_event = self._cancel_ensure_event
      worker = self._download_thread
      if cancel_event is None:
        return False
      cancel_event.set()

    if wait and worker is not None and worker is not threading.current_thread():
      worker.join(timeout=timeout)

    return True

  def wait_for_download(self, timeout: float | None = None) -> None:
    with self._lock:
      worker = self._download_thread

    if worker is not None and worker is not threading.current_thread():
      worker.join(timeout=timeout)

  def start_export_tensorrt(self, model_types: Sequence[ModelType] | None = None) -> bool:
    self._ensure_initialised()

    requested_types = list(dict.fromkeys(model_types)) if model_types is not None else None

    with self._lock:
      if self._state.downloading or self._state.tensorrt.exporting:
        return False
      needs_probe = not self._trt_env.probed

    if needs_probe:
      self.probe_tensorrt(force=False)

    with self._lock:
      if self._state.downloading or self._state.tensorrt.exporting:
        return False
      if not self._trt_env.cuda_available:
        raise ValueError("No NVIDIA CUDA GPU detected. TensorRT export requires an NVIDIA GPU.")
      if not self._trt_env.tensorrt_installed:
        raise ValueError("TensorRT runtime is not installed.")

      if requested_types is not None:
        assert self._manifest is not None
        non_custom = [
          model_type
          for model_type in requested_types
          if self._base_model_paths[model_type].name == self._manifest.models[model_type].file
        ]
        if not non_custom:
          raise ValueError("Custom models cannot be exported to TensorRT.")

      cancel_event = threading.Event()
      self._cancel_export_event = cancel_event
      self._export_log_buffer.reset()
      self._trt_env = replace(self._trt_env, exporting=True, error_message=None)
      self._state = replace(
        self._state,
        tensorrt=replace(self._trt_env),
      )

      worker = threading.Thread(
        target=self._run_export_worker,
        args=(cancel_event, requested_types),
        daemon=True,
        name="tensorrt_export_worker",
      )
      self._export_thread = worker
      worker.start()
      return True

  def cancel_export(self, *, wait: bool = False, timeout: float | None = None) -> bool:
    with self._lock:
      cancel_event = self._cancel_export_event
      worker = self._export_thread
      proc = self._active_export_process
      part_path = self._active_export_part_path
      if cancel_event is None:
        return False
      cancel_event.set()

    if proc is not None:
      kill_process_tree(proc)

    if part_path is not None:
      part_path.unlink(missing_ok=True)

    if wait and worker is not None and worker is not threading.current_thread():
      worker.join(timeout=timeout)

    return True

  def wait_for_export(self, timeout: float | None = None) -> None:
    with self._lock:
      worker = self._export_thread

    if worker is not None and worker is not threading.current_thread():
      worker.join(timeout=timeout)

  def subscribe_export_logs(
    self,
    loop: asyncio.AbstractEventLoop,
  ) -> tuple[list[str], asyncio.Queue[dict[str, Any] | None]]:
    return self._export_log_buffer.subscribe(loop)

  def unsubscribe_export_logs(
    self,
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[dict[str, Any] | None],
  ) -> None:
    self._export_log_buffer.unsubscribe(loop, queue)

  def close_export_log_streams(self) -> None:
    self._export_log_buffer.close_all()

  def set_tensorrt_fp16(self, model_type: ModelType, fp16: bool) -> ModelsState:
    self._ensure_initialised()
    fp16_bool = bool(fp16)

    with self._lock:
      if self._trt_env.exporting:
        raise RuntimeError("Cannot change TensorRT precision while an export is in progress.")
      assert self._models_dir is not None
      assert self._manifest is not None

      manifest_file = self._manifest.models[model_type].file
      if self._base_model_paths[model_type].name != manifest_file:
        raise ValueError(f"Cannot change TensorRT precision for custom model '{model_type}'.")

      self._settings.tensorrt_fp16[model_type] = fp16_bool
      write_model_settings(self._models_dir, self._settings)
      is_downloading = self._state.downloading

    if is_downloading:
      self._patch_item_tensorrt(model_type, fp16=fp16_bool)
      return self._snapshot()
    return self.inspect(force=False)

  def set_model_runtime(self, model_type: ModelType, runtime: ModelRuntime) -> ModelsState:
    self._ensure_initialised()

    with self._lock:
      needs_inspect = not self._inspected and not self._state.downloading and not self._trt_env.exporting
    if needs_inspect:
      self.inspect(force=False)

    with self._lock:
      if self._trt_env.exporting:
        raise RuntimeError("Cannot change model runtime while a TensorRT export is in progress.")
      assert self._models_dir is not None
      assert self._manifest is not None

      manifest_file = self._manifest.models[model_type].file
      if self._base_model_paths[model_type].name != manifest_file:
        raise ValueError(f"Cannot change runtime for custom model '{model_type}'.")

      self._settings.model_runtimes[model_type] = runtime
      if runtime == ModelRuntime.ONNX:
        self._seeded_engine_paths.pop(model_type, None)
      write_model_settings(self._models_dir, self._settings)

      updated_models: list[ModelItemState] = []
      for item in self._state.models:
        if item.type != model_type:
          updated_models.append(item)
          continue
        active_runtime = self._compute_active_runtime(
          is_custom=item.is_custom,
          preferred_runtime=runtime,
          engine_status=item.tensorrt.status,
          tensorrt_installed=self._trt_env.tensorrt_installed,
        )
        updated_models.append(
          replace(
            item,
            preferred_runtime=runtime,
            active_runtime=active_runtime,
          )
        )

      self._state = replace(self._state, models=updated_models)
      return self._snapshot()

  def delete_tensorrt_engine(self, model_type: ModelType) -> ModelsState:
    self._ensure_initialised()

    with self._lock:
      if self._state.downloading or self._trt_env.exporting:
        raise RuntimeError("Cannot delete TensorRT engine while a model operation is in progress.")
      assert self._models_dir is not None
      assert self._manifest is not None
      manifest_file = self._manifest.models[model_type].file
      if self._base_model_paths[model_type].name != manifest_file:
        raise ValueError(f"Cannot delete TensorRT engine for custom model '{model_type}'.")
      models_dir = self._models_dir

    delete_engines_for_model(models_dir, model_type, manifest_file)

    with self._lock:
      self._settings.model_runtimes[model_type] = ModelRuntime.ONNX
      self._seeded_engine_paths.pop(model_type, None)
      write_model_settings(models_dir, self._settings)

    return self.inspect(force=False)

  @property
  def model_paths(self) -> dict[ModelType, Path]:
    with self._lock:
      if not self._initialised:
        return {}

      if self._state.models:
        paths: dict[ModelType, Path] = {}
        by_type = {m.type: m for m in self._state.models}
        for model_type in ModelType:
          item = by_type.get(model_type)
          if (
            item is not None
            and item.active_runtime == ActiveModelRuntime.TENSORRT
            and item.tensorrt.engine_path is not None
          ):
            paths[model_type] = Path(item.tensorrt.engine_path)
          else:
            paths[model_type] = self._base_model_paths[model_type]
        return paths

      paths = dict(self._base_model_paths)
      for model_type, engine_path in self._seeded_engine_paths.items():
        if engine_path.is_file():
          paths[model_type] = engine_path
      return paths

  @property
  def model_thresholds(self) -> ModelThresholds:
    with self._lock:
      return dict(self._model_thresholds)

  @staticmethod
  def _load_model_thresholds(manifest: Manifest) -> ModelThresholds:
    model_thresholds: ModelThresholds = {}
    for model_type, model_manifest in manifest.models.items():
      if model_manifest.thresholds is not None:
        model_thresholds[model_type] = model_manifest.thresholds

    return model_thresholds

  @staticmethod
  def _resolve_model_paths(
    models_dir: Path,
    overrides: dict[ModelType, Path | None] | None,
    manifest: Manifest,
  ) -> dict[ModelType, Path]:
    paths: dict[ModelType, Path] = {}
    for model_type, model_manifest in manifest.models.items():
      override_path = overrides.get(model_type) if overrides is not None else None
      paths[model_type] = (
        override_path.resolve() if override_path is not None else (models_dir / model_manifest.file).resolve()
      )

    return paths

  @staticmethod
  def _compute_active_runtime(
    *,
    is_custom: bool,
    preferred_runtime: ModelRuntime,
    engine_status: TensorRtEngineStatus,
    tensorrt_installed: bool,
  ) -> ActiveModelRuntime:
    if is_custom:
      return ActiveModelRuntime.CUSTOM
    if (
      preferred_runtime == ModelRuntime.TENSORRT
      and tensorrt_installed
      and engine_status == TensorRtEngineStatus.READY
    ):
      return ActiveModelRuntime.TENSORRT
    return ActiveModelRuntime.ONNX

  @staticmethod
  def _clone_item(item: ModelItemState) -> ModelItemState:
    return replace(item, tensorrt=replace(item.tensorrt))

  def _ensure_initialised(self) -> None:
    with self._lock:
      if not self._initialised:
        raise RuntimeError("ModelManager must be initialised before use")

  def _log(self, message: str) -> None:
    if self._on_log is not None:
      try:
        self._on_log(message)
      except Exception:
        pass

  def _snapshot(self) -> ModelsState:
    with self._lock:
      return ModelsState(
        manifest_version=self._state.manifest_version,
        manifest_tag=self._state.manifest_tag,
        checking=self._state.checking,
        downloading=self._state.downloading,
        all_ready=self._state.all_ready,
        models=[self._clone_item(m) for m in self._state.models],
        tensorrt=replace(self._state.tensorrt),
        error_message=self._state.error_message,
      )

  def _sync_models_with_trt_env_unlocked(self) -> None:
    updated_models: list[ModelItemState] = []
    for item in self._state.models:
      active_runtime = self._compute_active_runtime(
        is_custom=item.is_custom,
        preferred_runtime=item.preferred_runtime,
        engine_status=item.tensorrt.status,
        tensorrt_installed=self._trt_env.tensorrt_installed,
      )
      updated_models.append(
        item if active_runtime == item.active_runtime else replace(item, active_runtime=active_runtime)
      )
    self._state = replace(
      self._state,
      models=updated_models,
      tensorrt=replace(self._trt_env),
    )

  def _set_active_export_process(self, proc: subprocess.Popen[str] | None, part_path: Path | None) -> None:
    with self._lock:
      self._active_export_process = proc
      self._active_export_part_path = part_path

  def _run_inspect(self, *, force: bool, allow_during_busy: bool) -> ModelsState:
    self._ensure_initialised()

    pending_to_hash: list[tuple[int, ModelItemState, Path, int, str, int]] = []
    resolved_items: list[ModelItemState] = []

    with self._lock:
      if not allow_during_busy and (self._state.downloading or self._trt_env.exporting):
        return self._snapshot()

      manifest = self._manifest
      models_dir = self._models_dir
      assert manifest is not None
      assert models_dir is not None
      base_model_paths = dict(self._base_model_paths)
      batch_sizes = dict(self._batch_sizes)
      model_runtimes = dict(self._settings.model_runtimes)
      tensorrt_fp16 = dict(self._settings.tensorrt_fp16)
      trt_env = replace(self._trt_env)
      cache_copy = {} if force else dict(self._verified_cache)

    manifest_version = manifest.version or None
    manifest_tag = manifest.tag or None

    for model_type, entry in manifest.models.items():
      manifest_file = entry.file
      expected_size = entry.size
      expected_sha256 = entry.sha256

      resolved_path = base_model_paths[model_type]
      file_name = resolved_path.name
      is_custom = file_name != manifest_file
      configured_batch_size = batch_sizes[model_type]
      configured_fp16 = tensorrt_fp16.get(model_type, False)
      preferred_runtime = model_runtimes.get(model_type, ModelRuntime.ONNX)

      tensorrt_state = (
        create_empty_model_tensorrt_state(configured_batch_size, configured_fp16)
        if is_custom
        else inspect_tensorrt_engine(
          models_dir=models_dir,
          model_type=model_type,
          onnx_file=manifest_file,
          expected_sha256=expected_sha256,
          configured_batch_size=configured_batch_size,
          configured_fp16=configured_fp16,
          trt_env=trt_env,
        )
      )

      active_runtime = self._compute_active_runtime(
        is_custom=is_custom,
        preferred_runtime=preferred_runtime,
        engine_status=tensorrt_state.status,
        tensorrt_installed=trt_env.tensorrt_installed,
      )

      if is_custom:
        with self._lock:
          self._verified_cache.pop(model_type, None)
        exists = resolved_path.is_file()
        resolved_items.append(
          ModelItemState(
            type=model_type,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=None,
            downloaded_bytes=None,
            percent=None,
            is_custom=True,
            status=ModelItemStatus.CUSTOM_OK if exists else ModelItemStatus.CUSTOM_MISSING,
            preferred_runtime=preferred_runtime,
            active_runtime=active_runtime,
            tensorrt=tensorrt_state,
            error_message=None if exists else f"Custom model not found: {resolved_path}",
          )
        )
        continue

      try:
        st = resolved_path.stat()
      except OSError:
        st = None

      if st is None or not resolved_path.is_file():
        with self._lock:
          self._verified_cache.pop(model_type, None)
        resolved_items.append(
          ModelItemState(
            type=model_type,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.MISSING,
            preferred_runtime=preferred_runtime,
            active_runtime=active_runtime,
            tensorrt=tensorrt_state,
            error_message=None,
          )
        )
        continue

      if st.st_size != expected_size:
        with self._lock:
          self._verified_cache.pop(model_type, None)
        resolved_items.append(
          ModelItemState(
            type=model_type,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.INVALID,
            preferred_runtime=preferred_runtime,
            active_runtime=active_runtime,
            tensorrt=tensorrt_state,
            error_message="Existing file size or SHA-256 checksum does not match manifest.",
          )
        )
        continue

      cached = cache_copy.get(model_type)
      if (
        cached is not None
        and cached.resolved_path == str(resolved_path)
        and cached.size == st.st_size
        and cached.mtime_ns == st.st_mtime_ns
        and cached.sha256 == expected_sha256.lower()
      ):
        resolved_items.append(
          ModelItemState(
            type=model_type,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.VALID,
            preferred_runtime=preferred_runtime,
            active_runtime=active_runtime,
            tensorrt=tensorrt_state,
            error_message=None,
          )
        )
        continue

      item = ModelItemState(
        type=model_type,
        file_name=file_name,
        resolved_path=str(resolved_path),
        expected_size=expected_size,
        downloaded_bytes=None,
        percent=None,
        is_custom=False,
        status=ModelItemStatus.VERIFYING,
        preferred_runtime=preferred_runtime,
        active_runtime=active_runtime,
        tensorrt=tensorrt_state,
        error_message=None,
      )
      idx = len(resolved_items)
      resolved_items.append(item)
      pending_to_hash.append((idx, item, resolved_path, st.st_size, expected_sha256, st.st_mtime_ns))

    if pending_to_hash:
      with self._lock:
        if not allow_during_busy and (self._state.downloading or self._trt_env.exporting):
          return self._snapshot()
        self._state = ModelsState(
          manifest_version=manifest_version,
          manifest_tag=manifest_tag,
          checking=True,
          downloading=self._state.downloading,
          all_ready=False,
          models=[self._clone_item(m) for m in resolved_items],
          tensorrt=replace(self._trt_env),
          error_message=None,
        )

      for idx, item, resolved_path, file_size, expected_sha256, mtime_ns in pending_to_hash:
        try:
          actual_sha256 = compute_sha256(resolved_path)
          is_valid = actual_sha256.lower() == expected_sha256.lower()
        except OSError:
          is_valid = False

        with self._lock:
          if is_valid:
            self._verified_cache[item.type] = _VerifiedCacheEntry(
              resolved_path=str(resolved_path),
              size=file_size,
              mtime_ns=mtime_ns,
              sha256=expected_sha256.lower(),
            )
          else:
            self._verified_cache.pop(item.type, None)

        resolved_items[idx] = replace(
          item,
          status=ModelItemStatus.VALID if is_valid else ModelItemStatus.INVALID,
          error_message=(
            None
            if is_valid
            else "Existing file size or SHA-256 checksum does not match manifest."
          ),
        )

    custom_missing = [m for m in resolved_items if m.status == ModelItemStatus.CUSTOM_MISSING]
    error_message = (
      "; ".join(m.error_message for m in custom_missing if m.error_message)
      if custom_missing
      else None
    )

    with self._lock:
      if not allow_during_busy and (self._state.downloading or self._trt_env.exporting):
        return self._snapshot()
      self._state = ModelsState(
        manifest_version=manifest_version,
        manifest_tag=manifest_tag,
        checking=False,
        downloading=self._state.downloading,
        all_ready=self._compute_all_ready(resolved_items),
        models=resolved_items,
        tensorrt=replace(self._trt_env),
        error_message=error_message,
      )
      self._inspected = True
      return self._snapshot()

  def _patch_item(self, model_type: ModelType, **changes: Any) -> None:
    with self._lock:
      updated = [
        replace(m, **changes) if m.type == model_type else m
        for m in self._state.models
      ]
      self._state = ModelsState(
        manifest_version=self._state.manifest_version,
        manifest_tag=self._state.manifest_tag,
        checking=self._state.checking,
        downloading=self._state.downloading,
        all_ready=self._compute_all_ready(updated),
        models=updated,
        tensorrt=replace(self._trt_env),
        error_message=self._state.error_message,
      )

  def _patch_item_tensorrt(
    self,
    model_type: ModelType,
    *,
    preferred_runtime: ModelRuntime | None = None,
    **trt_changes: Any,
  ) -> None:
    with self._lock:
      updated: list[ModelItemState] = []
      for item in self._state.models:
        if item.type != model_type:
          updated.append(item)
          continue
        next_trt = replace(item.tensorrt, **trt_changes)
        next_preferred = preferred_runtime if preferred_runtime is not None else item.preferred_runtime
        next_active = self._compute_active_runtime(
          is_custom=item.is_custom,
          preferred_runtime=next_preferred,
          engine_status=next_trt.status,
          tensorrt_installed=self._trt_env.tensorrt_installed,
        )
        updated.append(
          replace(
            item,
            preferred_runtime=next_preferred,
            active_runtime=next_active,
            tensorrt=next_trt,
          )
        )
      self._state = replace(
        self._state,
        models=updated,
        tensorrt=replace(self._trt_env),
      )

  def _download_missing_onnx(
    self,
    target_models: Sequence[ModelItemState],
    cancel_event: threading.Event,
  ) -> tuple[bool, list[str]]:
    with self._lock:
      manifest = self._manifest
      assert manifest is not None

    to_download = [
      m
      for m in target_models
      if not m.is_custom
      and m.status in (ModelItemStatus.MISSING, ModelItemStatus.INVALID, ModelItemStatus.ERROR)
    ]

    if not to_download or cancel_event.is_set():
      return cancel_event.is_set(), []

    cancelled = False
    errors: list[str] = []
    self._log(f"[cyan]Ensuring {len(to_download)} model(s)...[/cyan]")
    with self._client_factory() as http_client:
      for item in to_download:
        if cancel_event.is_set():
          cancelled = True
          break

        entry = manifest.models[item.type]
        manifest_file = entry.file
        expected_size = entry.size
        expected_sha256 = entry.sha256
        download_url = self._resolve_download_url(manifest, manifest_file)
        resolved_path = Path(item.resolved_path)

        self._patch_item(
          item.type,
          status=ModelItemStatus.DOWNLOADING,
          downloaded_bytes=0,
          percent=0.0,
          error_message=None,
        )
        self._log(f"[blue]Downloading {item.file_name}...[/blue]")

        def _on_progress(
          downloaded: int,
          total: int | None,
          _type: ModelType = item.type,
          _expected: int = expected_size,
        ) -> None:
          denom = total if total else _expected
          pct = min(100.0, round((downloaded / denom) * 100.0, 1)) if denom else 0.0
          self._patch_item(
            _type,
            status=ModelItemStatus.DOWNLOADING,
            downloaded_bytes=downloaded,
            percent=pct,
          )

        try:
          self._download_model_file(
            download_url,
            resolved_path,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            client=http_client,
            on_progress=_on_progress,
            cancel_event=cancel_event,
          )
          try:
            st = resolved_path.stat()
            with self._lock:
              self._verified_cache[item.type] = _VerifiedCacheEntry(
                resolved_path=str(resolved_path),
                size=st.st_size,
                mtime_ns=st.st_mtime_ns,
                sha256=expected_sha256.lower(),
              )
          except OSError:
            pass

          self._patch_item(
            item.type,
            status=ModelItemStatus.VALID,
            downloaded_bytes=expected_size,
            percent=100.0,
            error_message=None,
          )
          self._log(f"[green]Verified {item.file_name}[/green]")
        except DownloadCancelledError:
          cancelled = True
          self._log(f"[yellow]Cancelled download of {item.file_name}[/yellow]")
          break
        except Exception as exc:
          msg = str(exc)
          errors.append(f"{item.type.value} ({item.file_name}): {msg}")
          self._patch_item(
            item.type,
            status=ModelItemStatus.ERROR,
            downloaded_bytes=None,
            percent=None,
            error_message=msg,
          )
          self._log(f"[red]Failed to download {item.file_name}: {msg}[/red]")

    return cancelled, errors

  def _run_ensure_worker(
    self,
    cancel_event: threading.Event,
  ) -> None:
    cancelled = False
    errors: list[str] = []

    try:
      with self._inspect_lock:
        inspected = self._run_inspect(force=False, allow_during_busy=True)

      target_models = inspected.models

      custom_missing = [m for m in target_models if m.status == ModelItemStatus.CUSTOM_MISSING]
      if custom_missing:
        errors.extend(
          m.error_message or f"Custom model not found: {m.resolved_path}"
          for m in custom_missing
        )

      cancelled, download_errors = self._download_missing_onnx(target_models, cancel_event)
      errors.extend(download_errors)
    except Exception as exc:
      errors.append(str(exc))
      self._log(f"[red]Model ensure failed: {exc}[/red]")
    finally:
      with self._lock:
        self._cancel_ensure_event = None
        self._download_thread = None
        self._state = ModelsState(
          manifest_version=self._state.manifest_version,
          manifest_tag=self._state.manifest_tag,
          checking=False,
          downloading=False,
          all_ready=self._compute_all_ready(self._state.models),
          models=self._state.models,
          tensorrt=replace(self._trt_env),
          error_message="; ".join(errors) if errors else None,
        )

      if cancelled:
        try:
          self.inspect(force=False)
        except Exception:
          pass

  def _run_export_worker(
    self,
    cancel_event: threading.Event,
    requested_types: list[ModelType] | None,
  ) -> None:
    cancelled = False
    errors: list[str] = []
    item_errors: dict[ModelType, str] = {}

    try:
      with self._inspect_lock:
        inspected = self._run_inspect(force=False, allow_during_busy=True)

      requested_set = set(requested_types) if requested_types is not None else None
      candidates = [
        m
        for m in inspected.models
        if not m.is_custom and (requested_set is None or m.type in requested_set)
      ]

      if not candidates:
        return

      needs_onnx_download = any(
        m.status in (ModelItemStatus.MISSING, ModelItemStatus.INVALID, ModelItemStatus.ERROR)
        for m in candidates
      )
      if needs_onnx_download and not cancel_event.is_set():
        self._export_log_buffer.append("==> Downloading missing ONNX model(s) before TensorRT export...")
        with self._lock:
          self._state = replace(self._state, downloading=True)
        try:
          dl_cancelled, dl_errors = self._download_missing_onnx(candidates, cancel_event)
          errors.extend(dl_errors)
          if dl_cancelled:
            cancelled = True
            self._export_log_buffer.append("==> TensorRT export cancelled.")
            return
        finally:
          with self._lock:
            self._state = replace(self._state, downloading=False)

      with self._inspect_lock:
        refreshed = self._run_inspect(force=False, allow_during_busy=True)

      with self._lock:
        manifest = self._manifest
        assert manifest is not None
        batch_sizes = dict(self._batch_sizes)
        tensorrt_fp16 = dict(self._settings.tensorrt_fp16)
        trt_env = replace(self._trt_env)

      targets: list[ExportTarget] = []
      for item in refreshed.models:
        if item.is_custom:
          continue
        if requested_set is not None and item.type not in requested_set:
          continue
        if item.status != ModelItemStatus.VALID:
          continue
        entry = manifest.models[item.type]
        targets.append(
          ExportTarget(
            type=item.type,
            onnx_path=Path(item.resolved_path),
            onnx_file=entry.file,
            onnx_sha256=entry.sha256,
            batch_size=batch_sizes[item.type],
          )
        )

      if not targets or cancel_event.is_set():
        cancelled = cancel_event.is_set()
        return

      for target in targets:
        self._patch_item_tensorrt(
          target.type,
          status=TensorRtEngineStatus.QUEUED,
          error_message=None,
        )

      self._log(f"[cyan]Exporting {len(targets)} model(s) to TensorRT...[/cyan]")
      self._export_log_buffer.append(f"==> Exporting {len(targets)} model(s) to TensorRT...")

      runner_supports_output_line = self._export_runner_supports_output_line()

      for index, target in enumerate(targets, start=1):
        if cancel_event.is_set():
          cancelled = True
          self._export_log_buffer.append("==> TensorRT export cancelled.")
          break

        fp16 = tensorrt_fp16.get(target.type, False)
        precision_label = "FP16" if fp16 else "FP32"

        self._patch_item_tensorrt(
          target.type,
          status=TensorRtEngineStatus.EXPORTING,
          error_message=None,
        )
        self._log(
          f"[blue][{index}/{len(targets)}] Exporting {target.onnx_file} "
          f"(batch={target.batch_size}, {precision_label})...[/blue]"
        )
        self._export_log_buffer.append(
          f"==> [{index}/{len(targets)}] Exporting {target.onnx_file} "
          f"(batch={target.batch_size}, {precision_label})..."
        )

        try:
          runner_kwargs: dict[str, Any] = {
            "fp16": fp16,
            "trt_env": trt_env,
            "cancel_event": cancel_event,
            "on_log": self._log,
            "on_process_change": self._set_active_export_process,
          }
          if runner_supports_output_line:
            runner_kwargs["on_output_line"] = self._export_log_buffer.append

          result = self._export_runner(target, **runner_kwargs)

          if cancel_event.is_set():
            cancelled = True
            self._export_log_buffer.append("==> TensorRT export cancelled.")
            break

          with self._lock:
            assert self._models_dir is not None
            self._settings.model_runtimes[target.type] = ModelRuntime.TENSORRT
            write_model_settings(self._models_dir, self._settings)
            if result.tensorrt_version:
              self._trt_env = replace(self._trt_env, tensorrt_version=result.tensorrt_version)
              trt_env = replace(self._trt_env)

          self._patch_item_tensorrt(
            target.type,
            preferred_runtime=ModelRuntime.TENSORRT,
            status=TensorRtEngineStatus.READY,
            engine_file=result.engine_file,
            engine_path=str(result.engine_path),
            engine_size=result.engine_size,
            built_batch_size=target.batch_size,
            fp16=fp16,
            built_fp16=fp16,
            stale_reason=None,
            error_message=None,
          )
          self._log(f"[green]Exported {result.engine_file}[/green]")
          self._export_log_buffer.append(f"==> Exported {result.engine_file}")
        except ExportCancelledError:
          cancelled = True
          self._log("[yellow]TensorRT export cancelled[/yellow]")
          self._export_log_buffer.append("==> TensorRT export cancelled.")
          break
        except Exception as exc:
          if cancel_event.is_set():
            cancelled = True
            self._log("[yellow]TensorRT export cancelled[/yellow]")
            self._export_log_buffer.append("==> TensorRT export cancelled.")
            break
          msg = str(exc)
          errors.append(f"{target.type} ({target.onnx_file}): {msg}")
          item_errors[target.type] = msg
          self._patch_item_tensorrt(
            target.type,
            status=TensorRtEngineStatus.ERROR,
            error_message=msg,
          )
          self._log(f"[red]Failed to export {target.onnx_file}: {msg}[/red]")
          self._export_log_buffer.append(f"==> Failed to export {target.onnx_file}: {msg}")

      if not cancelled:
        if errors:
          self._export_log_buffer.append(f"==> TensorRT export finished with {len(errors)} error(s).")
        else:
          self._export_log_buffer.append("==> TensorRT export completed.")
    except Exception as exc:
      if cancel_event.is_set():
        cancelled = True
        self._export_log_buffer.append("==> TensorRT export cancelled.")
      else:
        errors.append(str(exc))
        self._log(f"[red]TensorRT export failed: {exc}[/red]")
        self._export_log_buffer.append(f"==> TensorRT export failed: {exc}")
    finally:
      with self._lock:
        self._active_export_process = None
        self._active_export_part_path = None
        self._state = replace(self._state, downloading=False)

      try:
        with self._inspect_lock:
          self._run_inspect(force=False, allow_during_busy=True)
      except Exception:
        pass

      if item_errors and not cancelled:
        for model_type, msg in item_errors.items():
          self._patch_item_tensorrt(
            model_type,
            status=TensorRtEngineStatus.ERROR,
            error_message=msg,
          )

      with self._lock:
        self._cancel_export_event = None
        self._export_thread = None
        self._trt_env = replace(
          self._trt_env,
          exporting=False,
          error_message="\n".join(errors) if (errors and not cancelled) else None,
        )
        self._state = replace(
          self._state,
          downloading=False,
          tensorrt=replace(self._trt_env),
        )

  def _export_runner_supports_output_line(self) -> bool:
    try:
      params = inspect.signature(self._export_runner).parameters
    except (TypeError, ValueError):
      return False
    return "on_output_line" in params or any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

  @staticmethod
  def _resolve_download_url(manifest: Manifest, file_name: str) -> str:
    if manifest.base_url:
      return f"{manifest.base_url.rstrip('/')}/{file_name}"

    return f"https://github.com/{manifest.repository}/releases/download/{manifest.tag}/{file_name}"

  @staticmethod
  def _download_model_file(
    download_url: str,
    destination: Path,
    *,
    expected_size: int | None,
    expected_sha256: str | None,
    client: httpx.Client,
    on_progress: Callable[[int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
  ) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f"{destination.name}.part")

    try:
      digest = hashlib.sha256()
      downloaded_bytes = 0
      last_emit = 0.0

      with client.stream("GET", download_url) as response:
        response.raise_for_status()
        total_bytes = expected_size
        if total_bytes is None:
          content_length = response.headers.get("content-length")
          if content_length and content_length.isdigit():
            total_bytes = int(content_length)

        with tmp_path.open("wb") as out_file:
          for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
            if cancel_event is not None and cancel_event.is_set():
              raise DownloadCancelledError(f"Download cancelled for {destination.name}")

            if not chunk:
              continue

            out_file.write(chunk)
            digest.update(chunk)
            downloaded_bytes += len(chunk)

            if on_progress is not None:
              now = time.monotonic()
              if now - last_emit >= PROGRESS_INTERVAL_SECONDS:
                on_progress(downloaded_bytes, total_bytes)
                last_emit = now

      if on_progress is not None:
        on_progress(downloaded_bytes, expected_size)

      if expected_size is not None and downloaded_bytes != expected_size:
        raise RuntimeError(
          f"Downloaded size mismatch for {destination.name}: "
          f"expected {expected_size} bytes, got {downloaded_bytes} bytes"
        )

      actual_sha256 = digest.hexdigest()
      if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        raise RuntimeError(
          f"SHA-256 checksum mismatch for {destination.name}: "
          f"expected {expected_sha256}, got {actual_sha256}"
        )

      os.replace(tmp_path, destination)
    except BaseException:
      tmp_path.unlink(missing_ok=True)
      raise

  @staticmethod
  def _compute_all_ready(models: Sequence[ModelItemState]) -> bool:
    return len(models) > 0 and all(
      m.status in (ModelItemStatus.VALID, ModelItemStatus.CUSTOM_OK) for m in models
    )

  @staticmethod
  def _default_http_client_factory() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0))
