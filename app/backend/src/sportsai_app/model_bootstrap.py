from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable, Sequence

from dotenv import load_dotenv
import httpx
from sportsai_model.manifest import ModelType, load_manifest

from sportsai_app import constants
from sportsai_app.common import optional_env_path

CHUNK_SIZE = 1024 * 1024  # 1 MiB
PROGRESS_INTERVAL_SECONDS = 0.25

MODEL_ENV_VARS: dict[ModelType, str] = {
  ModelType.SCENE_CLASS: "INFERENCE_SCENE_CLASS_MODEL",
  ModelType.EVENT_CLASS: "INFERENCE_EVENT_CLASS_MODEL",
  ModelType.PERSON_DETECTION: "INFERENCE_PERSON_DETECTION_MODEL",
  ModelType.PERSON_TRACK: "INFERENCE_PERSON_TRACK_REID_MODEL",
  ModelType.PERSON_CLASS: "INFERENCE_PERSON_CLASS_MODEL",
  ModelType.JERSEY_NUM_REGION_DETECTION: "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL",
  ModelType.JERSEY_NUM_CLASS: "INFERENCE_JERSEY_NUM_CLASS_MODEL",
}


class ModelStatus(StrEnum):
  VALID = "valid"
  MISSING = "missing"
  INVALID = "invalid"
  CUSTOM_OK = "custom-ok"
  CUSTOM_MISSING = "custom-missing"


class DownloadCancelledError(RuntimeError):
  pass


@dataclass
class ModelInspection:
  key: str
  env_var: str
  file_name: str
  manifest_file: str
  resolved_path: Path
  expected_size: int | None
  expected_sha256: str | None
  is_custom: bool
  status: ModelStatus
  download_url: str | None = None
  error_message: str | None = None

  def to_dict(self) -> dict[str, Any]:
    return {
      "key": self.key,
      "env_var": self.env_var,
      "file_name": self.file_name,
      "manifest_file": self.manifest_file,
      "resolved_path": str(self.resolved_path),
      "expected_size": self.expected_size,
      "expected_sha256": self.expected_sha256,
      "is_custom": self.is_custom,
      "status": self.status.value,
      "download_url": self.download_url,
      "error_message": self.error_message,
    }


def compute_sha256(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
  digest = hashlib.sha256()
  with file_path.open("rb") as f:
    while chunk := f.read(chunk_size):
      digest.update(chunk)
  return digest.hexdigest()


def verify_model_file(file_path: Path, expected_size: int, expected_sha256: str) -> ModelStatus:
  if not file_path.is_file():
    return ModelStatus.MISSING

  if file_path.stat().st_size != expected_size:
    return ModelStatus.INVALID

  actual_sha256 = compute_sha256(file_path)
  if actual_sha256.lower() != expected_sha256.lower():
    return ModelStatus.INVALID

  return ModelStatus.VALID


def resolve_models_dir(models_dir: Path | None = None) -> Path:
  if models_dir is not None:
    return models_dir.resolve()
  return optional_env_path("MODEL_PATH", default=constants.PROJECT_ROOT / "models").resolve()


def _resolve_download_url(manifest: dict[str, Any], file_name: str) -> str:
  base_url = manifest.get("base_url")
  if base_url:
    return f"{str(base_url).rstrip('/')}/{file_name}"

  repository = manifest["repository"]
  tag = manifest["tag"]
  return f"https://github.com/{repository}/releases/download/{tag}/{file_name}"


def inspect_models(
  models_dir: Path | None = None,
  model_keys: Sequence[str] | None = None,
) -> list[ModelInspection]:
  manifest = load_manifest()
  manifest_models: dict[str, dict[str, Any]] = dict(manifest["models"])
  resolved_dir = resolve_models_dir(models_dir)

  selected_keys: set[str] | None = None
  if model_keys is not None:
    selected_keys = set(model_keys)
    unknown = selected_keys - set(manifest_models.keys())
    if unknown:
      raise ValueError(f"Unknown model key(s): {', '.join(sorted(unknown))}")

  results: list[ModelInspection] = []

  for model_type, env_var in MODEL_ENV_VARS.items():
    key = model_type.value
    if selected_keys is not None and key not in selected_keys:
      continue

    entry = manifest_models[key]
    manifest_file: str = entry["file"]
    expected_size: int = int(entry["size"])
    expected_sha256: str = str(entry["sha256"])

    configured_path = optional_env_path(env_var, parent=resolved_dir)
    resolved_path = configured_path.resolve() if configured_path is not None else (resolved_dir / manifest_file)
    file_name = resolved_path.name
    is_custom = file_name != manifest_file

    if is_custom:
      exists = resolved_path.is_file()
      status = ModelStatus.CUSTOM_OK if exists else ModelStatus.CUSTOM_MISSING
      error_message = None if exists else f"Custom model not found: {resolved_path}"
      results.append(
        ModelInspection(
          key=key,
          env_var=env_var,
          file_name=file_name,
          manifest_file=manifest_file,
          resolved_path=resolved_path,
          expected_size=None,
          expected_sha256=None,
          is_custom=True,
          status=status,
          download_url=None,
          error_message=error_message,
        )
      )
      continue

    status = verify_model_file(resolved_path, expected_size, expected_sha256)
    error_message = (
      "Existing file size or SHA-256 checksum does not match manifest."
      if status == ModelStatus.INVALID
      else None
    )
    results.append(
      ModelInspection(
        key=key,
        env_var=env_var,
        file_name=file_name,
        manifest_file=manifest_file,
        resolved_path=resolved_path,
        expected_size=expected_size,
        expected_sha256=expected_sha256,
        is_custom=False,
        status=status,
        download_url=_resolve_download_url(manifest, manifest_file),
        error_message=error_message,
      )
    )

  return results


def download_model(
  item: ModelInspection,
  *,
  client: httpx.Client | None = None,
  on_progress: Callable[[int, int | None], None] | None = None,
  cancel_event: threading.Event | None = None,
) -> None:
  if not item.download_url:
    raise ValueError(f"No download URL available for model '{item.key}'")

  item.resolved_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = item.resolved_path.with_name(f"{item.resolved_path.name}.part")

  owns_client = client is None
  http_client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0))

  try:
    digest = hashlib.sha256()
    downloaded_bytes = 0
    last_emit = 0.0

    with http_client.stream("GET", item.download_url) as response:
      response.raise_for_status()
      total_bytes = item.expected_size
      if total_bytes is None:
        content_length = response.headers.get("content-length")
        if content_length and content_length.isdigit():
          total_bytes = int(content_length)

      with tmp_path.open("wb") as out_file:
        for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
          if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"Download cancelled for {item.file_name}")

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
      on_progress(downloaded_bytes, item.expected_size)

    if item.expected_size is not None and downloaded_bytes != item.expected_size:
      raise RuntimeError(
        f"Downloaded size mismatch for {item.file_name}: "
        f"expected {item.expected_size} bytes, got {downloaded_bytes} bytes"
      )

    actual_sha256 = digest.hexdigest()
    if item.expected_sha256 is not None and actual_sha256.lower() != item.expected_sha256.lower():
      raise RuntimeError(
        f"SHA-256 checksum mismatch for {item.file_name}: "
        f"expected {item.expected_sha256}, got {actual_sha256}"
      )

    os.replace(tmp_path, item.resolved_path)
  except BaseException:
    tmp_path.unlink(missing_ok=True)
    raise
  finally:
    if owns_client:
      http_client.close()


def ensure_models(
  models_dir: Path | None = None,
  *,
  model_keys: Sequence[str] | None = None,
  allow_download: bool = True,
  emit_event: Callable[[dict[str, Any]], None] | None = None,
  cancel_event: threading.Event | None = None,
  client: httpx.Client | None = None,
) -> list[ModelInspection]:
  def _emit(event: dict[str, Any]) -> None:
    if emit_event is not None:
      emit_event(event)

  items = inspect_models(models_dir=models_dir, model_keys=model_keys)
  _emit({"event": "inspect", "models": [item.to_dict() for item in items]})

  errors: list[str] = []
  downloaded_keys: list[str] = []

  owns_client = client is None
  http_client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0))

  try:
    for item in items:
      if item.status in (ModelStatus.VALID, ModelStatus.CUSTOM_OK):
        continue

      if item.status == ModelStatus.CUSTOM_MISSING:
        errors.append(item.error_message or f"Custom model not found: {item.resolved_path}")
        continue

      if not allow_download:
        errors.append(f"Model '{item.key}' ({item.file_name}) is {item.status.value} and auto-download is disabled.")
        continue

      _emit(
        {
          "event": "download_start",
          "key": item.key,
          "file_name": item.file_name,
          "url": item.download_url,
          "expected_size": item.expected_size,
        }
      )

      def _on_progress(downloaded: int, total: int | None, _item: ModelInspection = item) -> None:
        percent = (downloaded / total * 100.0) if total else None
        _emit(
          {
            "event": "download_progress",
            "key": _item.key,
            "file_name": _item.file_name,
            "downloaded_bytes": downloaded,
            "total_bytes": total,
            "percent": round(percent, 1) if percent is not None else None,
          }
        )

      try:
        download_model(
          item,
          client=http_client,
          on_progress=_on_progress,
          cancel_event=cancel_event,
        )
        item.status = ModelStatus.VALID
        item.error_message = None
        downloaded_keys.append(item.key)
        _emit(
          {
            "event": "download_complete",
            "key": item.key,
            "file_name": item.file_name,
            "resolved_path": str(item.resolved_path),
          }
        )
      except DownloadCancelledError as exc:
        _emit({"event": "error", "key": item.key, "message": str(exc)})
        raise
      except Exception as exc:
        item.error_message = str(exc)
        errors.append(f"{item.key} ({item.file_name}): {exc}")
        _emit({"event": "error", "key": item.key, "message": str(exc)})
  finally:
    if owns_client:
      http_client.close()

  _emit(
    {
      "event": "summary",
      "ok": len(errors) == 0,
      "downloaded": downloaded_keys,
      "errors": errors,
      "models": [item.to_dict() for item in items],
    }
  )

  if errors:
    raise RuntimeError(
      "Model bootstrap failed:\n" + "\n".join(f"  - {error}" for error in errors)
    )

  return items


def _env_flag_enabled(name: str, default: bool = True) -> bool:
  raw = os.getenv(name)
  if raw is None or not raw.strip():
    return default
  return raw.strip().lower() not in ("0", "false", "no", "off")


def _format_human_event(event: dict[str, Any]) -> None:
  kind = event.get("event")
  if kind == "inspect":
    valid_count = sum(
      1 for m in event["models"] if m["status"] in (ModelStatus.VALID.value, ModelStatus.CUSTOM_OK.value)
    )
    total = len(event["models"])
    print(f"[models] Verified {valid_count}/{total} models ready.", flush=True)
  elif kind == "download_start":
    size_mb = (event["expected_size"] / (1024 * 1024)) if event.get("expected_size") else 0.0
    print(f"[models] Downloading {event['file_name']} ({size_mb:.1f} MiB)...", flush=True)
  elif kind == "download_complete":
    print(f"[models] Verified {event['file_name']} -> {event['resolved_path']}", flush=True)
  elif kind == "error":
    print(f"[models] ERROR ({event.get('key', 'unknown')}): {event.get('message')}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="sportsai-models",
    description="Inspect, verify, and download SportsAI Studio ML models.",
  )
  subparsers = parser.add_subparsers(dest="command", required=True)

  for cmd_name, help_text in (
    ("inspect", "Inspect local model files and verify SHA-256 checksums against the manifest."),
    ("ensure", "Verify local models and download any missing or invalid ONNX models."),
  ):
    sub = subparsers.add_parser(cmd_name, help=help_text)
    sub.add_argument("--models-dir", type=Path, default=None, help="Directory containing models (default: MODEL_PATH).")
    sub.add_argument("--env-file", type=Path, default=None, help="Optional .env file to load before inspecting.")
    sub.add_argument("--models", nargs="+", default=None, help="Optional subset of manifest model keys to process.")
    sub.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON / JSON-lines output.")
    if cmd_name == "ensure":
      sub.add_argument(
        "--no-download",
        action="store_true",
        help="Validate only; fail if any required model is missing or invalid.",
      )

  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)

  if args.env_file is not None:
    if not args.env_file.is_file():
      print(f"Environment file not found: {args.env_file}", file=sys.stderr)
      return 1
    load_dotenv(args.env_file, override=False)

  cancel_event = threading.Event()

  def _handle_signal(_signum: int, _frame: Any) -> None:
    cancel_event.set()

  signal.signal(signal.SIGINT, _handle_signal)
  if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _handle_signal)

  try:
    if args.command == "inspect":
      items = inspect_models(models_dir=args.models_dir, model_keys=args.models)
      if args.json_output:
        print(json.dumps({"models": [item.to_dict() for item in items]}), flush=True)
      else:
        for item in items:
          print(f"{item.key:26s} {item.status.value:14s} {item.resolved_path}")
      all_ok = all(item.status in (ModelStatus.VALID, ModelStatus.CUSTOM_OK) for item in items)
      return 0 if all_ok else 1

    if args.command == "ensure":
      allow_download = (not args.no_download) and _env_flag_enabled("AUTO_DOWNLOAD_MODELS", default=True)
      emit = (
        (lambda ev: print(json.dumps(ev), flush=True))
        if args.json_output
        else _format_human_event
      )
      ensure_models(
        models_dir=args.models_dir,
        model_keys=args.models,
        allow_download=allow_download,
        emit_event=emit,
        cancel_event=cancel_event,
      )
      return 0
  except DownloadCancelledError as exc:
    if not args.json_output:
      print(f"[models] {exc}", file=sys.stderr)
    return 130
  except Exception as exc:
    if not args.json_output:
      print(str(exc), file=sys.stderr)
    return 1

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
