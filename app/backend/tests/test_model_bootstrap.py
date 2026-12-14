import hashlib
import json
from pathlib import Path
import threading

import httpx
import pytest

from sportsai_app import model_bootstrap
from sportsai_app.model_bootstrap import (
  DownloadCancelledError,
  ModelStatus,
  ensure_models,
  inspect_models,
  main,
)


def _make_manifest(files: dict[str, bytes]) -> dict:
  models = {}
  key_by_file = {
    "scene_class.onnx": "sceneClass",
    "event_class.onnx": "eventClass",
    "person_detection.onnx": "personDetection",
    "person_track.onnx": "personTrack",
    "person_class.onnx": "personClass",
    "jersey_num_region_detection.onnx": "jerseyNumRegionDetection",
    "jersey_num_class.onnx": "jerseyNumClass",
  }
  for file_name, key in key_by_file.items():
    data = files.get(file_name, f"default-{file_name}".encode())
    models[key] = {
      "file": file_name,
      "size": len(data),
      "sha256": hashlib.sha256(data).hexdigest(),
    }
  return {
    "version": "0.1",
    "tag": "models-v0.1",
    "repository": "example/repo",
    "base_url": "https://example.test/models/",
    "models": models,
  }


def _mock_client(payloads: dict[str, bytes]) -> httpx.Client:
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


def test_inspect_models_statuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  payloads = {
    "scene_class.onnx": b"scene-bytes",
    "event_class.onnx": b"event-bytes",
    "person_detection.onnx": b"person-det-bytes",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)

  # Clear any model env vars from the host environment
  for env_var in model_bootstrap.MODEL_ENV_VARS.values():
    monkeypatch.delenv(env_var, raising=False)

  # Valid manifest model
  (tmp_path / "scene_class.onnx").write_bytes(payloads["scene_class.onnx"])
  # Corrupted manifest model (same size, wrong content)
  (tmp_path / "event_class.onnx").write_bytes(b"X" * len(payloads["event_class.onnx"]))
  # Custom TensorRT engine present
  custom_engine = tmp_path / "person_detection_b16_fp16.engine"
  custom_engine.write_bytes(b"trt-engine")
  monkeypatch.setenv("INFERENCE_PERSON_DETECTION_MODEL", custom_engine.name)
  # Custom model missing
  monkeypatch.setenv("INFERENCE_PERSON_TRACK_REID_MODEL", "missing_custom.engine")

  items = {
    item.key: item
    for item in inspect_models(
      models_dir=tmp_path,
      model_keys=["sceneClass", "eventClass", "personDetection", "personTrack", "personClass"],
    )
  }

  assert items["sceneClass"].status == ModelStatus.VALID
  assert items["eventClass"].status == ModelStatus.INVALID
  assert items["personDetection"].status == ModelStatus.CUSTOM_OK
  assert items["personDetection"].is_custom is True
  assert items["personTrack"].status == ModelStatus.CUSTOM_MISSING
  assert items["personClass"].status == ModelStatus.MISSING


def test_ensure_models_downloads_missing_and_invalid_and_skips_valid_and_custom(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
):
  payloads = {
    "scene_class.onnx": b"scene-bytes-123",
    "event_class.onnx": b"event-bytes-456",
    "person_detection.onnx": b"det-bytes-789",
  }
  manifest = _make_manifest(payloads)
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)
  for env_var in model_bootstrap.MODEL_ENV_VARS.values():
    monkeypatch.delenv(env_var, raising=False)

  # Pre-populate scene_class as valid, event_class as corrupt, person_detection as custom engine
  (tmp_path / "scene_class.onnx").write_bytes(payloads["scene_class.onnx"])
  (tmp_path / "event_class.onnx").write_bytes(b"corrupt")
  (tmp_path / "person_detection_b16_fp16.engine").write_bytes(b"engine")
  monkeypatch.setenv("INFERENCE_PERSON_DETECTION_MODEL", "person_detection_b16_fp16.engine")

  events: list[dict] = []
  download_payloads = {
    "event_class.onnx": payloads["event_class.onnx"],
    "person_class.onnx": b"default-person_class.onnx",
  }

  with _mock_client(download_payloads) as client:
    items = ensure_models(
      models_dir=tmp_path,
      model_keys=["sceneClass", "eventClass", "personDetection", "personClass"],
      allow_download=True,
      emit_event=events.append,
      client=client,
    )

  by_key = {item.key: item for item in items}
  assert by_key["sceneClass"].status == ModelStatus.VALID
  assert by_key["eventClass"].status == ModelStatus.VALID
  assert by_key["personDetection"].status == ModelStatus.CUSTOM_OK
  assert by_key["personClass"].status == ModelStatus.VALID
  assert (tmp_path / "event_class.onnx").read_bytes() == payloads["event_class.onnx"]
  assert (tmp_path / "person_class.onnx").read_bytes() == b"default-person_class.onnx"
  assert not (tmp_path / "event_class.onnx.part").exists()

  summary = [ev for ev in events if ev["event"] == "summary"][-1]
  assert summary["ok"] is True
  assert summary["downloaded"] == ["eventClass", "personClass"]


def test_ensure_models_fails_on_checksum_mismatch_and_cleans_part_file(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
):
  manifest = _make_manifest({"scene_class.onnx": b"expected-bytes"})
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)
  monkeypatch.delenv("INFERENCE_SCENE_CLASS_MODEL", raising=False)

  with _mock_client({"scene_class.onnx": b"tampered-bytes"}) as client:
    with pytest.raises(RuntimeError, match="SHA-256 checksum mismatch"):
      ensure_models(models_dir=tmp_path, model_keys=["sceneClass"], allow_download=True, client=client)

  assert not (tmp_path / "scene_class.onnx").exists()
  assert not (tmp_path / "scene_class.onnx.part").exists()


def test_ensure_models_no_download_fails_when_missing(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
):
  manifest = _make_manifest({"scene_class.onnx": b"expected-bytes"})
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)
  monkeypatch.delenv("INFERENCE_SCENE_CLASS_MODEL", raising=False)

  with pytest.raises(RuntimeError, match="auto-download is disabled"):
    ensure_models(models_dir=tmp_path, model_keys=["sceneClass"], allow_download=False)


def test_ensure_models_respects_cancel_event(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
):
  manifest = _make_manifest({"scene_class.onnx": b"expected-bytes"})
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)
  monkeypatch.delenv("INFERENCE_SCENE_CLASS_MODEL", raising=False)

  cancel_event = threading.Event()
  cancel_event.set()

  with _mock_client({"scene_class.onnx": b"expected-bytes"}) as client:
    with pytest.raises(DownloadCancelledError):
      ensure_models(
        models_dir=tmp_path,
        model_keys=["sceneClass"],
        allow_download=True,
        cancel_event=cancel_event,
        client=client,
      )

  assert not (tmp_path / "scene_class.onnx").exists()
  assert not (tmp_path / "scene_class.onnx.part").exists()


def test_cli_inspect_and_ensure_json(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  capsys: pytest.CaptureFixture[str],
):
  payload = b"cli-scene-bytes"
  manifest = _make_manifest({"scene_class.onnx": payload})
  monkeypatch.setattr(model_bootstrap, "load_manifest", lambda: manifest)
  monkeypatch.delenv("INFERENCE_SCENE_CLASS_MODEL", raising=False)

  # Missing model -> inspect returns 1
  rc = main(["inspect", "--models-dir", str(tmp_path), "--models", "sceneClass", "--json"])
  assert rc == 1
  parsed = json.loads(capsys.readouterr().out)
  assert parsed["models"][0]["status"] == "missing"

  # AUTO_DOWNLOAD_MODELS=false -> ensure returns 1
  monkeypatch.setenv("AUTO_DOWNLOAD_MODELS", "false")
  rc = main(["ensure", "--models-dir", str(tmp_path), "--models", "sceneClass", "--json"])
  assert rc == 1
  lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
  assert lines[-1]["event"] == "summary"
  assert lines[-1]["ok"] is False

  # Valid model -> inspect returns 0
  (tmp_path / "scene_class.onnx").write_bytes(payload)
  rc = main(["inspect", "--models-dir", str(tmp_path), "--models", "sceneClass", "--json"])
  assert rc == 0
  parsed = json.loads(capsys.readouterr().out)
  assert parsed["models"][0]["status"] == "valid"
