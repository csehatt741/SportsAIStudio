from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import hashlib
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import httpx
from sportsai_model.manifest import ModelType, load_manifest

type HeadThresholds = list[float] | float
type ModelThresholds = dict[ModelType, dict[str, HeadThresholds]]

CHUNK_SIZE = 1024 * 1024  # 1 MiB
PROGRESS_INTERVAL_SECONDS = 1

class DownloadCancelledError(RuntimeError):
  pass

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
  key: str
  file_name: str
  resolved_path: str
  expected_size: int | None
  downloaded_bytes: int | None
  percent: float | None
  is_custom: bool
  status: ModelItemStatus
  error_message: str | None = None


@dataclass
class ModelsState:
  manifest_version: str | None
  manifest_tag: str | None
  checking: bool
  downloading: bool
  all_ready: bool
  models: list[ModelItemState]
  error_message: str | None = None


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
  ) -> None:
    self._client_factory = client_factory or self._default_http_client_factory
    self._on_log = on_log
    self._lock = threading.RLock()
    self._inspect_lock = threading.Lock()
    self._verified_cache: dict[str, _VerifiedCacheEntry] = {}
    self._initialised = False
    self._inspected = False
    self._download_thread: threading.Thread | None = None
    self._cancel_ensure_event: threading.Event | None = None
    self._manifest: dict[str, Any] | None = None
    self._model_paths: dict[ModelType, Path] = {}
    self._model_thresholds: ModelThresholds = {}
    self._state = ModelsState(
      manifest_version=None,
      manifest_tag=None,
      checking=False,
      downloading=False,
      all_ready=False,
      models=[],
      error_message=None,
    )

  def initialise(
    self,
    models_dir: Path,
    model_overrides: dict[ModelType, Path | None] | None = None,
  ) -> None:
    manifest = load_manifest()
    model_paths = self._resolve_model_paths(
      models_dir=models_dir,
      overrides=model_overrides,
      manifest=manifest,
    )
    model_thresholds = self._load_model_thresholds(manifest=manifest)

    with self._lock:
      self._manifest = manifest
      self._model_paths = model_paths
      self._model_thresholds = model_thresholds
      self._initialised = True

  def get_state(self, *, ensure_inspected: bool = False) -> ModelsState:
    with self._lock:
      needs_inspect = ensure_inspected and not self._inspected and not self._state.checking and not self._state.downloading
    if needs_inspect:
      return self.inspect(force=False)
    return self._snapshot()

  def is_downloading(self) -> bool:
    with self._lock:
      return self._state.downloading

  def are_all_models_ready(self) -> bool:
    with self._lock:
      return self._state.all_ready

  def inspect(self, force: bool = False) -> ModelsState:
    self._ensure_initialised()

    with self._lock:
      if self._state.downloading:
        return self._snapshot()

    with self._inspect_lock:
      with self._lock:
        if self._state.downloading:
          return self._snapshot()
        if force:
          self._verified_cache.clear()

      return self._run_inspect(force=force, allow_during_download=False)

  def start_ensure(self) -> bool:
    self._ensure_initialised()

    with self._lock:
      assert self._manifest is not None
      if self._state.downloading:
        return False

      cancel_event = threading.Event()
      self._cancel_ensure_event = cancel_event
      self._state = ModelsState(
        manifest_version=self._state.manifest_version,
        manifest_tag=self._state.manifest_tag,
        checking=self._state.checking,
        downloading=True,
        all_ready=self._state.all_ready,
        models=[replace(m) for m in self._state.models],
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
      if cancel_event is None:
        return False
      cancel_event.set()

    if wait:
      self.wait_for_download(timeout=timeout)

    return True

  def wait_for_download(self, timeout: float | None = None) -> None:
    with self._lock:
      worker = self._download_thread

    if worker is not None and worker is not threading.current_thread():
      worker.join(timeout=timeout)

  @property
  def model_paths(self) -> dict[ModelType, Path]:
    with self._lock:
      return dict(self._model_paths)

  @property
  def model_thresholds(self) -> ModelThresholds:
    with self._lock:
      return dict(self._model_thresholds)

  @staticmethod
  def _load_model_thresholds(manifest: dict[str, Any]) -> ModelThresholds:
    manifest_models = dict(manifest["models"])

    model_thresholds: ModelThresholds = {}
    for model_type in ModelType:
      model_manifest = manifest_models[model_type.value]
      manifest_thresholds = model_manifest.get("thresholds")
      if manifest_thresholds is not None:
        model_thresholds[model_type] = manifest_thresholds

    return model_thresholds

  @staticmethod
  def _resolve_model_paths(
    models_dir: Path,
    overrides: dict[ModelType, Path | None] | None,
    manifest: dict[str, Any],
  ) -> dict[ModelType, Path]:
    manifest_models = dict(manifest["models"])

    paths: dict[ModelType, Path] = {}
    for model_type in ModelType:
      manifest_file = manifest_models[model_type.value]["file"]
      override_path = overrides.get(model_type) if overrides is not None else None
      paths[model_type] = (
        override_path.resolve() if override_path is not None else (models_dir / manifest_file).resolve()
      )

    return paths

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
        models=[replace(m) for m in self._state.models],
        error_message=self._state.error_message,
      )

  def _run_inspect(self, *, force: bool, allow_during_download: bool) -> ModelsState:
    self._ensure_initialised()

    pending_to_hash: list[tuple[int, ModelItemState, Path, int, str, int]] = []
    resolved_items: list[ModelItemState] = []

    with self._lock:
      if not allow_during_download and self._state.downloading:
        return self._snapshot()

      manifest = self._manifest
      assert manifest is not None
      model_paths = dict(self._model_paths)
      cache_copy = {} if force else dict(self._verified_cache)

    manifest_models: dict[str, dict[str, Any]] = dict(manifest["models"])
    manifest_version = str(manifest.get("version", "")) or None
    manifest_tag = str(manifest.get("tag", "")) or None

    for model_type in ModelType:
      key = model_type.value
      entry = manifest_models[key]
      manifest_file = str(entry["file"])
      expected_size = int(entry["size"])
      expected_sha256 = str(entry["sha256"])

      resolved_path = model_paths[model_type]
      file_name = resolved_path.name
      is_custom = file_name != manifest_file

      if is_custom:
        with self._lock:
          self._verified_cache.pop(key, None)
        exists = resolved_path.is_file()
        resolved_items.append(
          ModelItemState(
            key=key,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=None,
            downloaded_bytes=None,
            percent=None,
            is_custom=True,
            status=ModelItemStatus.CUSTOM_OK if exists else ModelItemStatus.CUSTOM_MISSING,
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
          self._verified_cache.pop(key, None)
        resolved_items.append(
          ModelItemState(
            key=key,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.MISSING,
            error_message=None,
          )
        )
        continue

      if st.st_size != expected_size:
        with self._lock:
          self._verified_cache.pop(key, None)
        resolved_items.append(
          ModelItemState(
            key=key,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.INVALID,
            error_message="Existing file size or SHA-256 checksum does not match manifest.",
          )
        )
        continue

      cached = cache_copy.get(key)
      if (
        cached is not None
        and cached.resolved_path == str(resolved_path)
        and cached.size == st.st_size
        and cached.mtime_ns == st.st_mtime_ns
        and cached.sha256 == expected_sha256.lower()
      ):
        resolved_items.append(
          ModelItemState(
            key=key,
            file_name=file_name,
            resolved_path=str(resolved_path),
            expected_size=expected_size,
            downloaded_bytes=None,
            percent=None,
            is_custom=False,
            status=ModelItemStatus.VALID,
            error_message=None,
          )
        )
        continue

      item = ModelItemState(
        key=key,
        file_name=file_name,
        resolved_path=str(resolved_path),
        expected_size=expected_size,
        downloaded_bytes=None,
        percent=None,
        is_custom=False,
        status=ModelItemStatus.VERIFYING,
        error_message=None,
      )
      idx = len(resolved_items)
      resolved_items.append(item)
      pending_to_hash.append((idx, item, resolved_path, st.st_size, expected_sha256, st.st_mtime_ns))

    if pending_to_hash:
      with self._lock:
        if not allow_during_download and self._state.downloading:
          return self._snapshot()
        self._state = ModelsState(
          manifest_version=manifest_version,
          manifest_tag=manifest_tag,
          checking=True,
          downloading=self._state.downloading,
          all_ready=False,
          models=[replace(m) for m in resolved_items],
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
            self._verified_cache[item.key] = _VerifiedCacheEntry(
              resolved_path=str(resolved_path),
              size=file_size,
              mtime_ns=mtime_ns,
              sha256=expected_sha256.lower(),
            )
          else:
            self._verified_cache.pop(item.key, None)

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
      if not allow_during_download and self._state.downloading:
        return self._snapshot()
      self._state = ModelsState(
        manifest_version=manifest_version,
        manifest_tag=manifest_tag,
        checking=False,
        downloading=self._state.downloading,
        all_ready=self._compute_all_ready(resolved_items),
        models=resolved_items,
        error_message=error_message,
      )
      self._inspected = True
      return self._snapshot()

  def _patch_item(self, key: str, **changes: Any) -> None:
    with self._lock:
      updated = [
        replace(m, **changes) if m.key == key else m
        for m in self._state.models
      ]
      self._state = ModelsState(
        manifest_version=self._state.manifest_version,
        manifest_tag=self._state.manifest_tag,
        checking=self._state.checking,
        downloading=self._state.downloading,
        all_ready=self._compute_all_ready(updated),
        models=updated,
        error_message=self._state.error_message,
      )

  def _run_ensure_worker(
    self,
    cancel_event: threading.Event,
  ) -> None:
    cancelled = False
    errors: list[str] = []

    try:
      with self._inspect_lock:
        inspected = self._run_inspect(force=False, allow_during_download=True)
      with self._lock:
        manifest = self._manifest
        assert manifest is not None

      manifest_models: dict[str, dict[str, Any]] = dict(manifest["models"])
      target_models = inspected.models

      custom_missing = [m for m in target_models if m.status == ModelItemStatus.CUSTOM_MISSING]
      if custom_missing:
        errors.extend(
          m.error_message or f"Custom model not found: {m.resolved_path}"
          for m in custom_missing
        )

      to_download = [
        m
        for m in target_models
        if not m.is_custom
        and m.status in (ModelItemStatus.MISSING, ModelItemStatus.INVALID, ModelItemStatus.ERROR)
      ]

      if to_download and not cancel_event.is_set():
        self._log(f"[cyan]Ensuring {len(to_download)} model(s)...[/cyan]")
        with self._client_factory() as http_client:
          for item in to_download:
            if cancel_event.is_set():
              cancelled = True
              break

            entry = manifest_models[item.key]
            manifest_file = str(entry["file"])
            expected_size = int(entry["size"])
            expected_sha256 = str(entry["sha256"])
            download_url = self._resolve_download_url(manifest, manifest_file)
            resolved_path = Path(item.resolved_path)

            self._patch_item(
              item.key,
              status=ModelItemStatus.DOWNLOADING,
              downloaded_bytes=0,
              percent=0.0,
              error_message=None,
            )
            self._log(f"[blue]Downloading {item.file_name}...[/blue]")

            def _on_progress(
              downloaded: int,
              total: int | None,
              _key: str = item.key,
              _expected: int = expected_size,
            ) -> None:
              denom = total if total else _expected
              pct = min(100.0, round((downloaded / denom) * 100.0, 1)) if denom else 0.0
              self._patch_item(
                _key,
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
                  self._verified_cache[item.key] = _VerifiedCacheEntry(
                    resolved_path=str(resolved_path),
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    sha256=expected_sha256.lower(),
                  )
              except OSError:
                pass

              self._patch_item(
                item.key,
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
              errors.append(f"{item.key} ({item.file_name}): {msg}")
              self._patch_item(
                item.key,
                status=ModelItemStatus.ERROR,
                downloaded_bytes=None,
                percent=None,
                error_message=msg,
              )
              self._log(f"[red]Failed to download {item.file_name}: {msg}[/red]")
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
          error_message="; ".join(errors) if errors else None,
        )

      if cancelled:
        try:
          self.inspect(force=False)
        except Exception:
          pass

  @staticmethod
  def _resolve_download_url(manifest: dict[str, Any], file_name: str) -> str:
    base_url = manifest.get("base_url")
    if base_url:
      return f"{str(base_url).rstrip('/')}/{file_name}"

    repository = manifest["repository"]
    tag = manifest["tag"]
    return f"https://github.com/{repository}/releases/download/{tag}/{file_name}"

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
