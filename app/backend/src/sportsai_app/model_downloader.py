import hashlib
import os
import requests

from github import Github, GithubException
from github.GitRelease import GitRelease
from github.GitReleaseAsset import GitReleaseAsset
from pathlib import Path
from rich import print
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn

from sportsai_model.manifest import ModelType, hash_model_file, load_manifest

type HeadThresholds = list[float] | float
type ModelThresholds = dict[ModelType, dict[str, HeadThresholds]]

REQUEST_TIMEOUT = 30
DOWNLOAD_CHUNK_SIZE = 1024 * 1024

def ensure_models(model_paths: dict[ModelType, Path], models_folder: Path) -> ModelThresholds:
  manifest = load_manifest()

  manifest_repository = str(manifest["repository"])
  manifest_tag = str(manifest["tag"])
  manifest_models = dict(manifest["models"])

  model_thresholds: ModelThresholds = {}
  release: GitRelease | None = None
  errors: list[str] = []

  for model_type, model_path in model_paths.items():
    model_mainfest = manifest_models[model_type.value]

    manifest_file = model_mainfest["file"]
    manifest_size = int(model_mainfest["size"])
    manifest_sha256 = str(model_mainfest["sha256"])
    manifest_thresholds = model_mainfest.get("thresholds")

    if manifest_thresholds is not None:
      model_thresholds[model_type] = manifest_thresholds

    if model_path is None:
      model_path = models_folder / manifest_file

      model_paths[model_type] = model_path
    
    if model_path.name != manifest_file:
      if not model_path.is_file():
        errors.append(f"Custom model for {model_type} not found: {model_path}")
      continue

    if _is_model_file_exists_and_valid(model_path, manifest_size, manifest_sha256):
      continue

    try:
      if release is None:
        release = _get_release(manifest_repository, manifest_tag)

      asset = _get_release_asset(release, manifest_file)

      _download_model(asset, model_path, manifest_size, manifest_sha256)
    except GithubException as e:
      errors.append(f"Downloading {manifest_file} failed: GitHub request failed ({e.status}): {_get_github_error_message(e)}")
    except Exception as e:
      errors.append(f"Downloading {manifest_file} failed: {e}")

  if errors:
    raise RuntimeError("Model setup failed:\n" + "\n".join(f"  - {error}" for error in errors))

  return model_paths, model_thresholds

def _is_model_file_exists_and_valid(model_path: Path, size: int, sha256: str) -> bool:
  if not model_path.is_file() or model_path.stat().st_size != size:
    return False

  return hash_model_file(model_path) == sha256

def _get_release(repository_name: str, tag: str) -> GitRelease:
  client = Github(timeout=REQUEST_TIMEOUT)

  return client.get_repo(repository_name).get_release(tag)

def _get_release_asset(release: GitRelease, file_name: str) -> GitReleaseAsset:
  for asset in release.get_assets():
    if asset.name == file_name:
      return asset

  raise FileNotFoundError(f"asset '{file_name}' not found in release '{release.tag_name}'")

def _download_model(asset: GitReleaseAsset, target_path: Path, size: int, sha256: str):
  target_path.parent.mkdir(parents=True, exist_ok=True)

  part_path = target_path.with_name(target_path.name + ".part")
  hasher = hashlib.sha256()
  downloaded = 0

  # PyGithub's asset.download_asset() buffers the whole body before yielding (its requests
  # session ignores stream=True), so stream the asset's API URL with requests instead.
  # requests drops the Authorization header when GitHub redirects to its storage host.
  headers = {"Accept": "application/octet-stream"}

  print(f"[blue]Downloading {asset.name}[/blue]")

  try:
    with requests.get(asset.url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT) as response:
      response.raise_for_status()

      with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
      ) as progress, open(part_path, "wb") as f:
        task = progress.add_task(f"  {target_path.name}", total=size)

        for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
          f.write(chunk)
          hasher.update(chunk)
          downloaded += len(chunk)
          progress.update(task, advance=len(chunk))

    if downloaded != size:
      raise ValueError(f"size mismatch: expected {size} bytes, got {downloaded}")

    if hasher.hexdigest() != sha256:
      raise ValueError(f"sha256 mismatch: expected {sha256}, got {hasher.hexdigest()}")

    os.replace(part_path, target_path)
  except BaseException:
    part_path.unlink(missing_ok=True)
    raise

  print(f"[green]Downloaded {target_path}[/green]")

def _get_github_error_message(e: GithubException) -> str:
  if isinstance(e.data, dict) and e.data.get("message"):
    return e.data["message"]
  return str(e)
