from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
from typing import Any, Callable

from rich.markup import escape as escape_markup
from sportsai_model.manifest import ModelType

TENSORRT_RESULT_PREFIX = "TENSORRT_EXPORT_RESULT="
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
DEFAULT_EXPORT_LOG_MAX_LINES = 2000


class ExportLogBuffer:
  def __init__(self, max_lines: int = DEFAULT_EXPORT_LOG_MAX_LINES) -> None:
    self._max_lines = max_lines
    self._lock = threading.Lock()
    self._lines: deque[str] = deque(maxlen=max_lines)
    self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]] = []

  @staticmethod
  def _enqueue(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[dict[str, Any] | None],
    payload: dict[str, Any] | None,
  ) -> None:
    def _put() -> None:
      if payload is None:
        while queue.full():
          try:
            queue.get_nowait()
          except asyncio.QueueEmpty:
            break
        try:
          queue.put_nowait(None)
        except asyncio.QueueFull:
          pass
        return

      if queue.full():
        try:
          queue.get_nowait()
        except asyncio.QueueEmpty:
          pass
      try:
        queue.put_nowait(payload)
      except asyncio.QueueFull:
        pass

    try:
      if not loop.is_closed():
        loop.call_soon_threadsafe(_put)
    except RuntimeError:
      pass

  def reset(self) -> None:
    with self._lock:
      self._lines.clear()
      for loop, queue in self._subscribers:
        self._enqueue(loop, queue, {"event": "reset"})

  def append(self, line: str) -> None:
    clean_line = _ANSI_ESCAPE_RE.sub("", line).rstrip("\r\n").replace("\r", "")
    if not clean_line.strip():
      return

    with self._lock:
      self._lines.append(clean_line)
      payload = {"event": "log", "line": clean_line}
      for loop, queue in self._subscribers:
        self._enqueue(loop, queue, payload)

  def subscribe(
    self,
    loop: asyncio.AbstractEventLoop,
  ) -> tuple[list[str], asyncio.Queue[dict[str, Any] | None]]:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=self._max_lines)
    with self._lock:
      snapshot = list(self._lines)
      self._subscribers.append((loop, queue))
    return snapshot, queue

  def unsubscribe(
    self,
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[dict[str, Any] | None],
  ) -> None:
    with self._lock:
      self._subscribers = [
        (sub_loop, sub_queue)
        for (sub_loop, sub_queue) in self._subscribers
        if sub_queue is not queue or sub_loop is not loop
      ]

  def close_all(self) -> None:
    with self._lock:
      for loop, queue in self._subscribers:
        self._enqueue(loop, queue, None)
      self._subscribers.clear()


class ExportCancelledError(RuntimeError):
  pass


class TensorRtEngineStatus(StrEnum):
  NONE = "none"
  QUEUED = "queued"
  EXPORTING = "exporting"
  READY = "ready"
  STALE = "stale"
  ERROR = "error"


@dataclass(frozen=True)
class TensorRtEngineMeta:
  model_type: ModelType
  engine_file: str
  source_onnx_file: str
  source_onnx_sha256: str
  batch_size: int
  opt_batch_size: int
  fp16: bool
  tensorrt_version: str | None
  gpu_name: str | None
  exported_at: str

  def to_dict(self) -> dict[str, Any]:
    return {
      "modelType": self.model_type,
      "engineFile": self.engine_file,
      "sourceOnnxFile": self.source_onnx_file,
      "sourceOnnxSha256": self.source_onnx_sha256,
      "batchSize": self.batch_size,
      "optBatchSize": self.opt_batch_size,
      "fp16": self.fp16,
      "tensorrtVersion": self.tensorrt_version,
      "gpuName": self.gpu_name,
      "exportedAt": self.exported_at,
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> TensorRtEngineMeta | None:
    try:
      model_type = str(data["modelType"])
      engine_file = str(data["engineFile"])
      source_onnx_file = str(data["sourceOnnxFile"])
      source_onnx_sha256 = str(data["sourceOnnxSha256"])
      batch_size = int(data["batchSize"])
      opt_batch_size = int(data.get("optBatchSize", batch_size))
      fp16 = bool(data["fp16"])
      trt_ver_raw = data.get("tensorrtVersion")
      tensorrt_version = str(trt_ver_raw) if isinstance(trt_ver_raw, str) else None
      gpu_raw = data.get("gpuName")
      gpu_name = str(gpu_raw) if isinstance(gpu_raw, str) else None
      exported_at = str(data.get("exportedAt", ""))
    except (KeyError, TypeError, ValueError):
      return None

    return cls(
      model_type=model_type,
      engine_file=engine_file,
      source_onnx_file=source_onnx_file,
      source_onnx_sha256=source_onnx_sha256,
      batch_size=batch_size,
      opt_batch_size=opt_batch_size,
      fp16=fp16,
      tensorrt_version=tensorrt_version,
      gpu_name=gpu_name,
      exported_at=exported_at,
    )


@dataclass(frozen=True)
class DiscoveredEngine:
  engine_file: str
  engine_path: Path
  size: int
  meta: TensorRtEngineMeta | None


@dataclass
class ModelTensorRtState:
  status: TensorRtEngineStatus
  engine_file: str | None
  engine_path: str | None
  engine_size: int | None
  batch_size: int
  built_batch_size: int | None
  fp16: bool
  built_fp16: bool | None
  stale_reason: str | None = None
  error_message: str | None = None


@dataclass
class TensorRtEnvironmentState:
  probed: bool
  probing: bool
  cuda_available: bool
  gpu_name: str | None
  tensorrt_installed: bool
  tensorrt_version: str | None
  exporting: bool
  error_message: str | None = None


@dataclass(frozen=True)
class ExportTarget:
  type: ModelType
  onnx_path: Path
  onnx_file: str
  onnx_sha256: str
  batch_size: int


@dataclass(frozen=True)
class ExportResult:
  engine_file: str
  engine_path: Path
  engine_size: int
  tensorrt_version: str | None


def create_initial_tensorrt_state() -> TensorRtEnvironmentState:
  return TensorRtEnvironmentState(
    probed=False,
    probing=False,
    cuda_available=False,
    gpu_name=None,
    tensorrt_installed=False,
    tensorrt_version=None,
    exporting=False,
    error_message=None,
  )


def create_empty_model_tensorrt_state(batch_size: int, fp16: bool = False) -> ModelTensorRtState:
  return ModelTensorRtState(
    status=TensorRtEngineStatus.NONE,
    engine_file=None,
    engine_path=None,
    engine_size=None,
    batch_size=batch_size,
    built_batch_size=None,
    fp16=fp16,
    built_fp16=None,
    stale_reason=None,
    error_message=None,
  )


def get_engine_meta_path(engine_path: Path) -> Path:
  return Path(f"{engine_path}.meta.json")


def build_expected_engine_file_name(onnx_file: str, batch_size: int, fp16: bool) -> str:
  stem = Path(onnx_file).stem
  precision = "fp16" if fp16 else "fp32"
  return f"{stem}_b{batch_size}_{precision}.engine"


def read_engine_meta(engine_path: Path) -> TensorRtEngineMeta | None:
  meta_path = get_engine_meta_path(engine_path)
  if not meta_path.is_file():
    return None
  try:
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return None
  if not isinstance(raw, dict):
    return None
  return TensorRtEngineMeta.from_dict(raw)


def write_engine_meta(engine_path: Path, meta: TensorRtEngineMeta) -> None:
  meta_path = get_engine_meta_path(engine_path)
  tmp_path = Path(f"{meta_path}.tmp")
  try:
    tmp_path.write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, meta_path)
  except BaseException:
    tmp_path.unlink(missing_ok=True)
    raise


def is_managed_engine_path(
  path: Path,
  models_dir: Path,
  model_type: ModelType,
  manifest_file: str,
) -> bool:
  """Return True if path points to a managed TensorRT engine with matching .meta.json in models_dir."""
  resolved = path.resolve()
  if resolved.suffix != ".engine":
    return False
  try:
    if resolved.parent.resolve() != models_dir.resolve():
      return False
  except OSError:
    return False
  stem = Path(manifest_file).stem
  if not resolved.name.startswith(f"{stem}_"):
    return False
  meta = read_engine_meta(resolved)
  return meta is not None and meta.model_type == model_type


def _parse_iso_timestamp(value: str) -> float:
  if not value:
    return 0.0
  try:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(normalized).timestamp()
  except ValueError:
    return 0.0


def discover_engine_for_model(
  models_dir: Path,
  model_type: ModelType,
  onnx_file: str,
  preferred_batch_size: int,
  preferred_fp16: bool,
) -> DiscoveredEngine | None:
  if not models_dir.is_dir():
    return None

  stem = Path(onnx_file).stem
  expected_file = build_expected_engine_file_name(onnx_file, preferred_batch_size, preferred_fp16)

  try:
    entries = list(models_dir.iterdir())
  except OSError:
    return None

  candidates: list[DiscoveredEngine] = []
  for full_path in entries:
    name = full_path.name
    if not name.endswith(".engine") or not name.startswith(f"{stem}_"):
      continue
    try:
      st = full_path.stat()
      if not full_path.is_file():
        continue
    except OSError:
      continue

    meta = read_engine_meta(full_path)
    if meta is not None and meta.model_type != model_type:
      continue

    candidates.append(
      DiscoveredEngine(
        engine_file=name,
        engine_path=full_path.resolve(),
        size=st.st_size,
        meta=meta,
      )
    )

  if not candidates:
    return None

  for candidate in candidates:
    if candidate.engine_file == expected_file:
      return candidate

  candidates.sort(
    key=lambda c: _parse_iso_timestamp(c.meta.exported_at) if c.meta is not None else 0.0,
    reverse=True,
  )
  return candidates[0]


def inspect_tensorrt_engine(
  models_dir: Path,
  model_type: ModelType,
  onnx_file: str,
  expected_sha256: str,
  configured_batch_size: int,
  configured_fp16: bool,
  trt_env: TensorRtEnvironmentState,
) -> ModelTensorRtState:
  discovered = discover_engine_for_model(
    models_dir=models_dir,
    model_type=model_type,
    onnx_file=onnx_file,
    preferred_batch_size=configured_batch_size,
    preferred_fp16=configured_fp16,
  )

  if discovered is None:
    return create_empty_model_tensorrt_state(configured_batch_size, configured_fp16)

  meta = discovered.meta
  if meta is None:
    return ModelTensorRtState(
      status=TensorRtEngineStatus.STALE,
      engine_file=discovered.engine_file,
      engine_path=str(discovered.engine_path),
      engine_size=discovered.size,
      batch_size=configured_batch_size,
      built_batch_size=None,
      fp16=configured_fp16,
      built_fp16=None,
      stale_reason="Missing build metadata — rebuild recommended.",
      error_message=None,
    )

  stale_reasons: list[str] = []
  if meta.source_onnx_sha256.lower() != expected_sha256.lower():
    stale_reasons.append("Source ONNX model changed")
  if (
    trt_env.probed
    and trt_env.tensorrt_version
    and meta.tensorrt_version
    and meta.tensorrt_version != trt_env.tensorrt_version
  ):
    stale_reasons.append(f"TensorRT version changed ({meta.tensorrt_version} -> {trt_env.tensorrt_version})")
  if (
    trt_env.probed
    and trt_env.gpu_name
    and meta.gpu_name
    and meta.gpu_name != trt_env.gpu_name
  ):
    stale_reasons.append(f"GPU changed ({meta.gpu_name} -> {trt_env.gpu_name})")
  if meta.batch_size < configured_batch_size:
    stale_reasons.append(f"Batch size increased ({meta.batch_size} -> {configured_batch_size})")

  stale_reason = "; ".join(stale_reasons) if stale_reasons else None

  return ModelTensorRtState(
    status=TensorRtEngineStatus.STALE if stale_reason else TensorRtEngineStatus.READY,
    engine_file=discovered.engine_file,
    engine_path=str(discovered.engine_path),
    engine_size=discovered.size,
    batch_size=configured_batch_size,
    built_batch_size=meta.batch_size,
    fp16=configured_fp16,
    built_fp16=meta.fp16,
    stale_reason=stale_reason,
    error_message=None,
  )


def delete_engines_for_model(models_dir: Path, model_type: ModelType, onnx_file: str) -> bool:
  if not models_dir.is_dir():
    return False

  stem = Path(onnx_file).stem
  removed = False
  for full_path in list(models_dir.iterdir()):
    name = full_path.name
    if not name.endswith(".engine") or not name.startswith(f"{stem}_"):
      continue
    meta = read_engine_meta(full_path)
    if meta is not None and meta.model_type != model_type:
      continue
    full_path.unlink(missing_ok=True)
    get_engine_meta_path(full_path).unlink(missing_ok=True)
    Path(f"{full_path}.part").unlink(missing_ok=True)
    removed = True

  return removed


def cleanup_old_engines_for_model(
  models_dir: Path,
  model_type: ModelType,
  onnx_file: str,
  keep_engine_file: str,
) -> None:
  if not models_dir.is_dir():
    return

  stem = Path(onnx_file).stem
  for full_path in list(models_dir.iterdir()):
    name = full_path.name
    if not name.endswith(".engine") or not name.startswith(f"{stem}_") or name == keep_engine_file:
      continue
    meta = read_engine_meta(full_path)
    if meta is None or meta.model_type == model_type:
      full_path.unlink(missing_ok=True)
      get_engine_meta_path(full_path).unlink(missing_ok=True)


def probe_tensorrt_environment() -> tuple[bool, str | None, bool, str | None]:
  cuda_available = False
  gpu_name: str | None = None
  tensorrt_installed = False
  tensorrt_version: str | None = None

  try:
    import torch

    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
      gpu_name = str(torch.cuda.get_device_name(0))
  except Exception:
    pass

  try:
    import tensorrt as trt

    tensorrt_installed = True
    version = getattr(trt, "__version__", None)
    tensorrt_version = str(version) if version is not None else None
  except Exception:
    pass

  return cuda_available, gpu_name, tensorrt_installed, tensorrt_version


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
  if proc.poll() is not None:
    return

  if os.name == "nt":
    try:
      creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
      subprocess.run(
        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        timeout=5.0,
        check=False,
      )
    except Exception:
      pass
    if proc.poll() is None:
      try:
        proc.kill()
      except OSError:
        pass
  else:
    try:
      os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError:
      try:
        proc.terminate()
      except OSError:
        pass
    try:
      proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
      try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
      except OSError:
        try:
          proc.kill()
        except OSError:
          pass


def run_export_subprocess(
  target: ExportTarget,
  *,
  fp16: bool,
  trt_env: TensorRtEnvironmentState,
  cancel_event: threading.Event,
  on_log: Callable[[str], None] | None = None,
  on_output_line: Callable[[str], None] | None = None,
  on_process_change: Callable[[subprocess.Popen[str] | None, Path | None], None] | None = None,
) -> ExportResult:
  if cancel_event.is_set():
    raise ExportCancelledError(f"TensorRT export cancelled before starting {target.onnx_file}")

  output_file = build_expected_engine_file_name(target.onnx_file, target.batch_size, fp16)
  output_path = (target.onnx_path.parent / output_file).resolve()
  part_path = Path(f"{output_path}.part")

  cmd = [
    sys.executable,
    "-m",
    "sportsai_app.inference.tensorrt_export",
    "--model",
    str(target.onnx_path),
    "--batch-size",
    str(target.batch_size),
    "--output",
    str(output_path),
    "--json-result",
  ]
  if fp16:
    cmd.append("--fp16")

  env = dict(os.environ)
  env["PYTHONUTF8"] = "1"

  popen_kwargs: dict[str, Any] = {
    "stdout": subprocess.PIPE,
    "stderr": subprocess.STDOUT,
    "text": True,
    "encoding": "utf-8",
    "errors": "replace",
    "bufsize": 1,
    "env": env,
  }
  if os.name == "nt":
    popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
  else:
    popen_kwargs["start_new_session"] = True

  proc = subprocess.Popen(cmd, **popen_kwargs)
  if on_process_change is not None:
    on_process_change(proc, part_path)

  result_payload: dict[str, Any] | None = None
  recent_lines: list[str] = []

  try:
    if cancel_event.is_set():
      kill_process_tree(proc)
      raise ExportCancelledError(f"TensorRT export cancelled for {target.onnx_file}")

    assert proc.stdout is not None
    for raw_line in proc.stdout:
      line = raw_line.rstrip("\r\n")
      stripped = line.strip()
      if not stripped:
        continue
      if stripped.startswith(TENSORRT_RESULT_PREFIX):
        try:
          parsed = json.loads(stripped[len(TENSORRT_RESULT_PREFIX) :])
          if isinstance(parsed, dict):
            result_payload = parsed
        except ValueError:
          pass
        continue

      recent_lines.append(stripped)
      if len(recent_lines) > 10:
        recent_lines.pop(0)
      if on_output_line is not None:
        on_output_line(line)
      if on_log is not None:
        on_log(escape_markup(stripped))

    return_code = proc.wait()

    if cancel_event.is_set():
      raise ExportCancelledError(f"TensorRT export cancelled for {target.onnx_file}")

    if return_code != 0:
      tail = recent_lines[-1] if recent_lines else f"Process exited with code {return_code}"
      raise RuntimeError(f"TensorRT export failed (exit code {return_code}): {tail}")

    final_size = 0
    trt_version = trt_env.tensorrt_version
    if result_payload is not None:
      size_raw = result_payload.get("size")
      if isinstance(size_raw, int):
        final_size = size_raw
      ver_raw = result_payload.get("tensorrt_version")
      if isinstance(ver_raw, str):
        trt_version = ver_raw

    if final_size == 0 and output_path.is_file():
      final_size = output_path.stat().st_size

    if not output_path.is_file():
      raise RuntimeError(f"Expected TensorRT engine was not created: {output_path}")

    cleanup_old_engines_for_model(
      models_dir=output_path.parent,
      model_type=target.type,
      onnx_file=target.onnx_file,
      keep_engine_file=output_file,
    )

    exported_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    write_engine_meta(
      output_path,
      TensorRtEngineMeta(
        model_type=target.type,
        engine_file=output_file,
        source_onnx_file=target.onnx_file,
        source_onnx_sha256=target.onnx_sha256.lower(),
        batch_size=target.batch_size,
        opt_batch_size=target.batch_size,
        fp16=fp16,
        tensorrt_version=trt_version,
        gpu_name=trt_env.gpu_name,
        exported_at=exported_at,
      ),
    )

    return ExportResult(
      engine_file=output_file,
      engine_path=output_path,
      engine_size=final_size,
      tensorrt_version=trt_version,
    )
  except BaseException:
    if proc.poll() is None:
      kill_process_tree(proc)
    part_path.unlink(missing_ok=True)
    raise
  finally:
    if proc.stdout is not None:
      try:
        proc.stdout.close()
      except OSError:
        pass
    if on_process_change is not None:
      on_process_change(None, None)

