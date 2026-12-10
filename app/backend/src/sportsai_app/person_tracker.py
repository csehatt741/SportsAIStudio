from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
import torch

from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.bot_sort import BOTSORT, BOTrack
from ultralytics.trackers.byte_tracker import STrack
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.stracks import multi_gmc, parse_bboxes
from ultralytics.utils import YAML
from ultralytics.utils.metrics import bbox_ioa

PERSON_TRACKER_CONFIG_PATH = Path(__file__).parent / "person_tracker.yaml"

KIT_COLOR_HUE_BINS = 18
KIT_COLOR_SATURATION_BINS = 2
KIT_COLOR_VALUE_BINS = 4  # achromatic pixels: black / dark / grey / white
KIT_COLOR_BINS = KIT_COLOR_HUE_BINS * KIT_COLOR_SATURATION_BINS + KIT_COLOR_VALUE_BINS
KIT_COLOR_MIN_PIXELS = 20
KIT_COLOR_SAMPLE_SIZE = (16, 32)  # (w, h) pixels sampled from the box centre; plenty for a colour distribution

def kit_color_histograms(image: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
  """Normalized colour histograms of the central part of person boxes (mostly shirt and shorts) in an RGB image.

  Chromatic pixels are binned by hue and saturation, achromatic ones (where hue is meaningless) by brightness, so
  black, white and coloured kits are all told apart. Pitch green is ignored. The kit colour separates players of
  different teams far more reliably than ReID embeddings, which mostly encode body shape and pose.

  All boxes are processed with a handful of array operations: the pipeline runs many Python threads, and per-box
  numpy calls would mostly wait for the GIL.

  Returns:
    (n, KIT_COLOR_BINS) histograms, all-zero rows where the colour is unknown (box too small or only pitch).
  """
  n = len(boxes_xyxy)
  histograms = np.zeros((n, KIT_COLOR_BINS), dtype=np.float32)

  if n == 0:
    return histograms

  h, w = image.shape[:2]
  sample_w, sample_h = KIT_COLOR_SAMPLE_SIZE
  boxes = np.clip(np.asarray(boxes_xyxy, dtype=float), 0, (w, h, w, h)).astype(int)
  box_w, box_h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
  x1, x2 = boxes[:, 0] + box_w // 5, boxes[:, 2] - box_w // 5
  y1, y2 = boxes[:, 1] + box_h // 5, boxes[:, 3] - box_h // 5
  valid = (x2 > x1) & (y2 > y1) & ((x2 - x1) * (y2 - y1) >= KIT_COLOR_MIN_PIXELS)

  # nearest-neighbour sampling keeps the actual pixel colours (interpolation would blend e.g. stripes into new colours)
  samples = np.zeros((n, sample_h, sample_w, 3), dtype=np.uint8)

  for i in np.flatnonzero(valid):
    samples[i] = cv2.resize(image[y1[i]:y2[i], x1[i]:x2[i]], KIT_COLOR_SAMPLE_SIZE, interpolation=cv2.INTER_NEAREST)

  hsv = cv2.cvtColor(samples.reshape(n * sample_h, sample_w, 3), cv2.COLOR_RGB2HSV).reshape(n, -1, 3).astype(np.int32)
  hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]

  pitch = (hue >= 35) & (hue <= 85) & (saturation >= 60) & (value >= 40)
  chromatic = (saturation >= 60) & (value >= 50)
  bins = np.where(
    chromatic,
    hue * KIT_COLOR_HUE_BINS // 180 * KIT_COLOR_SATURATION_BINS
    + np.minimum((saturation - 60) * KIT_COLOR_SATURATION_BINS // 196, KIT_COLOR_SATURATION_BINS - 1),
    KIT_COLOR_HUE_BINS * KIT_COLOR_SATURATION_BINS + value * KIT_COLOR_VALUE_BINS // 256,
  )

  keep = ~pitch & valid[:, None]
  flat_bins = (np.arange(n)[:, None] * KIT_COLOR_BINS + bins)[keep]
  counts = np.bincount(flat_bins, minlength=n * KIT_COLOR_BINS).reshape(n, KIT_COLOR_BINS).astype(np.float32)

  totals = counts.sum(axis=1)
  known = totals >= KIT_COLOR_MIN_PIXELS
  histograms[known] = counts[known] / totals[known, None]

  return histograms

class _OnnxReIDBackend:
  def __init__(self, model_path: Path, device: torch.device):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    providers = (
      [("CUDAExecutionProvider", {"device_id": device.index or 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
      if device.type == "cuda"
      else ["CPUExecutionProvider"]
    )

    self.session = ort.InferenceSession(str(model_path), options, providers=providers)
    self.device = device
    self.on_gpu = self.session.get_providers()[0] == "CUDAExecutionProvider"

    model_input = self.session.get_inputs()[0]
    model_output = self.session.get_outputs()[0]
    self.input_name = model_input.name
    self.output_name = model_output.name
    self.image_size = model_input.shape[2] if isinstance(model_input.shape[2], int) else 224
    self.embedding_size = model_output.shape[1]
    self.max_batch_size = 64

  def __call__(self, batch: torch.Tensor, stream: torch.cuda.Stream | None) -> np.ndarray:
    if not self.on_gpu:
      return self.session.run([self.output_name], {self.input_name: batch.cpu().numpy()})[0]

    # ONNX Runtime runs on its own stream: the preprocessing kernels must have finished writing the input
    stream.synchronize()

    io_binding = self.session.io_binding()
    io_binding.bind_input(self.input_name, "cuda", self.device.index or 0, np.float32, tuple(batch.shape), batch.data_ptr())
    io_binding.bind_output(self.output_name, "cuda", self.device.index or 0)
    self.session.run_with_iobinding(io_binding)

    return io_binding.copy_outputs_to_cpu()[0]

  def close(self) -> None:
    self.session = None


class _TensorRTReIDBackend:
  def __init__(self, model_path: Path, device: torch.device):
    if device.type != "cuda":
      raise ValueError("A TensorRT ReID engine requires a CUDA device")

    from sportsai_app.inference.tensorrt_inference_model import TensorRTInferenceModel
    import tensorrt as trt

    self.logger, self.runtime, self.engine, self.context = TensorRTInferenceModel.create_context(model_path)
    (self.input_name,), (self.output_name,) = TensorRTInferenceModel.get_io_names(self.engine)

    self.image_size = self.engine.get_tensor_shape(self.input_name)[2]
    self.embedding_size = self.engine.get_tensor_shape(self.output_name)[1]
    self.max_batch_size = self.engine.get_tensor_profile_shape(self.input_name, 0)[2][0]
    self.output_dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(self.output_name)))).dtype

  def __call__(self, batch: torch.Tensor, stream: torch.cuda.Stream) -> np.ndarray:
    self.context.set_input_shape(self.input_name, tuple(batch.shape))
    self.context.set_tensor_address(self.input_name, batch.data_ptr())

    output = torch.empty((batch.shape[0], self.embedding_size), dtype=self.output_dtype, device=batch.device)
    self.context.set_tensor_address(self.output_name, output.data_ptr())
    self.context.execute_async_v3(stream.cuda_stream)

    return output.float().cpu().numpy()  # enqueued on `stream` by the caller, waits for the engine

  def close(self) -> None:
    self.context = None
    self.engine = None
    self.runtime = None
    self.logger = None


class PersonReIDEncoder:
  """Batched ReID encoder for an ONNX model or a TensorRT engine (e.g. yolo26s-reid).

  Crops are taken like ultralytics' `ReID` does (box grown by 2% + 10 px, stretched to a square, [0, 1]) but in RGB
  order, which separates nearby players better, and all crops of a whole frame batch are embedded at once.
  """

  CROP_GAIN = 1.02
  CROP_PAD = 10

  def __init__(self, model_path: Path | str, device: str):
    self.device = torch.device(device)
    model_path = Path(model_path)

    if model_path.suffix == ".engine":
      self.backend = _TensorRTReIDBackend(model_path, self.device)
    else:
      self.backend = _OnnxReIDBackend(model_path, self.device)

    self.embedding_size: int = self.backend.embedding_size
    self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

  def encode(self, images: list[np.ndarray], boxes: list[np.ndarray]) -> list[np.ndarray]:
    """Embeddings for the xywh `boxes` of each RGB image, one row per box (zeros where the crop is empty)."""
    embeddings = [np.zeros((len(b), self.embedding_size), dtype=np.float32) for b in boxes]
    crops, owners = self._crop(images, boxes)

    if not owners:
      return embeddings

    with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
      for start in range(0, len(owners), self.backend.max_batch_size):
        chunk = crops[start:start + self.backend.max_batch_size]
        batch = torch.from_numpy(chunk).to(self.device).permute(0, 3, 1, 2).float().div_(255.0).contiguous()
        chunk_embeddings = self.backend(batch, self.stream)

        for (image_index, box_index), embedding in zip(owners[start:start + len(chunk)], chunk_embeddings):
          embeddings[image_index][box_index] = embedding

    return embeddings

  def close(self) -> None:
    if self.stream is not None:
      self.stream.synchronize()
      self.stream = None

    if self.backend is not None:
      self.backend.close()
      self.backend = None

  def _crop(self, images: list[np.ndarray], boxes: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Crops resized on the CPU: OpenCV releases the GIL, so this runs alongside the other pipeline threads (resizing
    crop by crop on the GPU is faster in isolation, but its many small Python-driven calls hold the GIL)."""
    size = self.backend.image_size
    crops = np.empty((sum(len(b) for b in boxes), size, size, 3), dtype=np.uint8)
    owners: list[tuple[int, int]] = []

    for image_index, (image, xywh) in enumerate(zip(images, boxes)):
      if len(xywh) == 0:
        continue

      h, w = image.shape[:2]
      wh = xywh[:, 2:4] * self.CROP_GAIN + self.CROP_PAD
      x1y1 = np.clip(xywh[:, :2] - wh / 2, 0, (w, h)).astype(int)
      x2y2 = np.clip(xywh[:, :2] + wh / 2, 0, (w, h)).astype(int)

      for box_index in np.flatnonzero(np.all(x2y2 > x1y1, axis=1)):
        (x1, y1), (x2, y2) = x1y1[box_index], x2y2[box_index]
        crops[len(owners)] = cv2.resize(image[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_LINEAR)
        owners.append((image_index, int(box_index)))

    return crops[:len(owners)], owners


class CameraMotionEstimator:
  """Camera motion between consecutive frames: sparse optical flow on a downscaled grayscale frame + RANSAC
  similarity transform, like ultralytics' GMC (sparseOptFlow).

  The RANSAC inliers (background points moving with the camera) are tracked on to the next frame; new corners are only
  detected every `redetect_interval` frames or when too few points survive, which is the expensive part.
  """

  MIN_INLIERS = 10
  # 2 pyramid levels with a 15 px window follow ~100 px/frame of camera motion at full resolution, and are ~3x cheaper
  # than OpenCV's defaults (21 px, 3 levels) with the same accuracy on broadcast footage
  FLOW_WINDOW = (15, 15)
  FLOW_LEVELS = 2

  def __init__(self, downscale: int, max_corners: int, redetect_interval: int):
    self.downscale = downscale
    self.max_corners = max_corners
    self.redetect_interval = redetect_interval
    self.reset()

  def reset(self) -> None:
    self._prev_gray: np.ndarray | None = None
    self._prev_points: np.ndarray | None = None
    self._frames_since_detection = 0

  def estimate(self, image: np.ndarray) -> np.ndarray:
    """2x3 transform mapping positions in the previous frame to this (RGB) frame; identity if unknown."""
    h, w = image.shape[:2]
    # downscale first: converting the full-resolution frame to grayscale costs more than the rest of the resize
    gray = cv2.cvtColor(cv2.resize(image, (w // self.downscale, h // self.downscale)), cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3)
    tracked_points = None

    if self._prev_gray is not None and self._prev_points is not None and len(self._prev_points) > self.MIN_INLIERS:
      points, status, _ = cv2.calcOpticalFlowPyrLK(
        self._prev_gray, gray, self._prev_points, None, winSize=self.FLOW_WINDOW, maxLevel=self.FLOW_LEVELS
      )
      good = status.ravel().astype(bool)

      if good.sum() > self.MIN_INLIERS:
        transform, inliers = cv2.estimateAffinePartial2D(self._prev_points[good], points[good], method=cv2.RANSAC)

        if transform is not None and inliers is not None and inliers.sum() >= self.MIN_INLIERS:
          tracked_points = points[good][inliers.ravel().astype(bool)]
          warp = transform
          warp[:, 2] *= self.downscale

    self._frames_since_detection += 1

    if (
      tracked_points is None
      or len(tracked_points) < self.max_corners // 2
      or self._frames_since_detection >= self.redetect_interval
    ):
      tracked_points = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_corners, qualityLevel=0.01, minDistance=8, blockSize=3)
      self._frames_since_detection = 0

    self._prev_gray = gray
    self._prev_points = tracked_points

    return warp


class PersonTrack(BOTrack):
  """BoT-SORT track with a kit colour memory next to the ReID feature, neither of which learns from occluded detections.

  When two players overlap, a crop contains parts of both. Blending it into the track's appearance would make the two
  tracks look alike and invite an identity swap when the players separate, so such detections update the motion
  state only (unless the track has no appearance yet).
  """

  COLOR_ALPHA = 0.9

  def __init__(
      self,
      xywh: np.ndarray,
      score: float,
      cls: int,
      feat: np.ndarray | None = None,
      color: np.ndarray | None = None,
      occluded: bool = False,
    ):
    super().__init__(xywh, score, cls, feat)
    self.color = color
    self.smooth_color = None if color is None else color.copy()
    self.occluded = occluded

  def update(self, new_track: "PersonTrack", frame_id: int) -> None:
    if new_track.occluded and self.smooth_feat is not None:
      STrack.update(self, new_track, frame_id)
    else:
      super().update(new_track, frame_id)

    self._learn_color(new_track)

  def re_activate(self, new_track: "PersonTrack", frame_id: int, new_id: bool = False) -> None:
    if new_track.occluded and self.smooth_feat is not None:
      STrack.re_activate(self, new_track, frame_id, new_id)
    else:
      super().re_activate(new_track, frame_id, new_id)

    self._learn_color(new_track)

  def _learn_color(self, new_track: "PersonTrack") -> None:
    if new_track.color is None or (new_track.occluded and self.smooth_color is not None):
      return

    if self.smooth_color is None:
      self.smooth_color = new_track.color.copy()
    else:
      self.smooth_color = self.COLOR_ALPHA * self.smooth_color + (1.0 - self.COLOR_ALPHA) * new_track.color


class PersonTracker(BOTSORT):
  """BoT-SORT (camera motion compensation + appearance) tuned for players crossing, colliding and occluding each other.

  - Appearance (ReID embedding and kit colour) is blended into the association cost (`appearance_weight`) instead of
    stock BoT-SORT's `min(iou_cost, appearance_cost)`, so a wrong-looking pairing costs more even when boxes overlap.
  - Kit colour vetoes pairings between clearly different kits (`color_veto_thresh`), in both association stages:
    ReID alone cannot tell teams apart reliably, it mostly encodes body shape and pose.
  - A detection overlapping another detection or another track's predicted box (`occlusion_thresh`) does not update
    the matched track's appearance, so merged boxes of colliding players do not mix their appearances.

  Use `track()` with a batch of frames: camera motion (CPU) and appearance (GPU) are computed chunk by chunk in two
  background threads while the frames of the chunks that are ready are associated, so the three stages overlap.
  """

  CHUNK_FRAMES = 4
  CROWDED_LOST_FRAMES = 10  # lost tracks this recent still count as a player that may hide in a detection

  def __init__(self, args: SimpleNamespace):
    if args.with_reid and args.model == "auto":
      raise ValueError("PersonTracker needs a ReID model path, 'auto' (detector features) is not supported")

    if args.gmc_method not in ("sparseOptFlow", "none"):
      raise ValueError(f"Unsupported gmc_method '{args.gmc_method}', use 'sparseOptFlow' or 'none'")

    # the parent would load ultralytics' (slower) ReID encoder and GMC, ours are created below
    super().__init__(SimpleNamespace(**{**vars(args), "with_reid": False, "gmc_method": "none"}))
    self.args = args

    self.encoder = PersonReIDEncoder(args.model, args.device) if args.with_reid else None
    self.camera_motion = (
      CameraMotionEstimator(args.gmc_downscale, args.gmc_max_corners, args.gmc_redetect_interval)
      if args.gmc_method == "sparseOptFlow" else None
    )
    self.reid_near_factor: float = args.reid_near_factor
    self.reid_refresh_interval: int = args.reid_refresh_interval
    self.appearance_weight: float = args.appearance_weight
    self.appearance_veto_thresh: float = args.appearance_veto_thresh
    self.color_veto_thresh: float = args.color_veto_thresh
    self.occlusion_thresh: float = args.occlusion_thresh
    self._reid_size = self.encoder.embedding_size if self.encoder is not None else 0
    self._described_frames = 0

    # one thread each: chunks must be processed in frame order (camera motion is stateful)
    self._camera_motion_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera_motion")
    self._appearance_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="appearance")
    self._warp: np.ndarray | None = None
    self._frame_xyxy: np.ndarray | None = None

  def track(self, images: list[np.ndarray], results: list, resets: list[bool]) -> list[np.ndarray]:
    """Track a batch of consecutive frames.

    Args:
      images: RGB frames.
      results: Detections of each frame (ultralytics `Boxes`).
      resets: Whether the tracker must be reset before the frame (scene cut).

    Returns:
      The tracker output of each frame (rows of x1, y1, x2, y2, track_id, score, cls, detection index).
    """
    chunks = [slice(s, s + self.CHUNK_FRAMES) for s in range(0, len(images), self.CHUNK_FRAMES)]

    warp_futures = [
      self._camera_motion_executor.submit(self._estimate_camera_motion, images[c], resets[c])
      if self.camera_motion is not None else None
      for c in chunks
    ]
    appearance_futures = [self._appearance_executor.submit(self._describe, images[c], results[c]) for c in chunks]

    outputs = []

    for chunk, warp_future, appearance_future in zip(chunks, warp_futures, appearance_futures):
      chunk_results = results[chunk]
      warps = warp_future.result() if warp_future is not None else [None] * len(chunk_results)
      appearances = appearance_future.result()

      for result, appearance, warp, reset in zip(chunk_results, appearances, warps, resets[chunk]):
        if reset:
          self.reset()

        self._warp = warp
        outputs.append(self.update(result, None, appearance))
        self._warp = None

    return outputs

  def close(self) -> None:
    if self._camera_motion_executor is not None:
      self._camera_motion_executor.shutdown(wait=True)
      self._camera_motion_executor = None

    if self._appearance_executor is not None:
      self._appearance_executor.shutdown(wait=True)
      self._appearance_executor = None

    if self.encoder is not None:
      self.encoder.close()
      self.encoder = None

  def _estimate_camera_motion(self, images: list[np.ndarray], resets: list[bool]) -> list[np.ndarray]:
    warps = []

    for image, reset in zip(images, resets):
      if reset:
        self.camera_motion.reset()

      warps.append(self.camera_motion.estimate(image))

    return warps

  def _describe(self, images: list[np.ndarray], results: list) -> list[np.ndarray]:
    """Appearance of each detection: ReID embedding followed by the kit colour histogram, zeros where unknown.

    ReID embeddings are only computed for high-confidence detections (low-confidence ones are matched by IoU and kit
    colour) and only where they can make a difference: for detections with another detection nearby, where players
    can be mixed up, every frame; for isolated players every `reid_refresh_interval` frames, to keep the track's
    appearance memory fresh. Two detections competing for the same track are always near each other, so they are
    compared on equal terms.
    """
    appearances = [np.zeros((len(r), self._reid_size + KIT_COLOR_BINS), dtype=np.float32) for r in results]

    if self.encoder is not None:
      selected = []

      for result in results:
        candidates = np.asarray(result.conf) >= self.args.track_high_thresh
        # refreshes are staggered over the detections so that no frame gets all of them at once
        refresh = (self._described_frames + np.arange(len(candidates))) % self.reid_refresh_interval == 0
        candidates &= refresh | self._near_other_detections(np.asarray(result.xywh))

        selected.append(np.flatnonzero(candidates))
        self._described_frames += 1

      embeddings = self.encoder.encode(images, [np.asarray(r.xywh)[s] for r, s in zip(results, selected)])

      for appearance, s, e in zip(appearances, selected, embeddings):
        appearance[s, :self._reid_size] = e

    for appearance, image, result in zip(appearances, images, results):
      appearance[:, self._reid_size:] = kit_color_histograms(image, np.asarray(result.xyxy))

    return appearances

  def _near_other_detections(self, xywh: np.ndarray) -> np.ndarray:
    """Detections whose centre is within `reid_near_factor` box heights of another detection's centre."""
    if len(xywh) < 2:
      return np.zeros(len(xywh), dtype=bool)

    distances = np.linalg.norm(xywh[:, None, :2] - xywh[None, :, :2], axis=2)
    np.fill_diagonal(distances, np.inf)
    limits = self.reid_near_factor * np.maximum(xywh[:, None, 3], xywh[None, :, 3])

    return (distances < limits).any(axis=1)

  def update(self, results, img: np.ndarray | None = None, feats: np.ndarray | None = None, **kwargs) -> np.ndarray:
    self._frame_xyxy = np.asarray(results.xyxy, dtype=np.float32)
    return super().update(results, img, feats, **kwargs)

  def _pre_first_associate(self, strack_pool: list[PersonTrack], unconfirmed: list[PersonTrack], img, results_high) -> None:
    if self._warp is not None:
      multi_gmc(strack_pool, self._warp)
      multi_gmc(unconfirmed, self._warp)

  def init_track(self, results, feats: np.ndarray | None = None) -> list[PersonTrack]:
    if len(results) == 0:
      return []

    bboxes = parse_bboxes(results)
    occluded = self._get_occluded_mask(np.asarray(results.xyxy, dtype=np.float32))

    if isinstance(feats, np.ndarray) and feats.ndim == 2 and feats.shape[1] == self._reid_size + KIT_COLOR_BINS:
      embeddings, colors = feats[:, :self._reid_size], feats[:, self._reid_size:]
    else:
      embeddings = colors = [None] * len(bboxes)

    def known(values: np.ndarray | None) -> np.ndarray | None:
      return values if values is not None and values.size and values.any() else None

    return [
      PersonTrack(xywh, s, c, known(e), known(col), bool(o))
      for xywh, s, c, e, col, o in zip(bboxes, results.conf, results.cls, embeddings, colors, occluded)
    ]

  def _get_occluded_mask(self, xyxy: np.ndarray) -> np.ndarray:
    """Detections whose box is covered by any other detection in the frame by more than `occlusion_thresh`."""
    if self._frame_xyxy is None or len(self._frame_xyxy) < 2:
      return np.zeros(len(xyxy), dtype=bool)

    # bbox_ioa(a, b)[i, j] = intersection(a_i, b_j) / area(b_j) -> how much of detection j is covered by box i
    coverage = bbox_ioa(self._frame_xyxy, xyxy)

    # ignore each detection's overlap with itself
    coverage[np.all(np.isclose(self._frame_xyxy[:, None, :], xyxy[None, :, :]), axis=2)] = 0.0

    return coverage.max(axis=0) > self.occlusion_thresh

  def _apply_matches(self, matches, pool: list[PersonTrack], detections: list[PersonTrack], activated: list, refind: list) -> None:
    self._mark_crowded_detections(matches, pool, detections)
    super()._apply_matches(matches, pool, detections, activated, refind)

  def _mark_crowded_detections(self, matches, pool: list[PersonTrack], detections: list[PersonTrack]) -> None:
    """Flag matched detections that overlap another (recently seen) track's predicted box as occluded.

    When colliding players are detected as one merged box there is no second detection to reveal the occlusion, but
    the other player's track still predicts a box inside it.
    """
    if len(matches) == 0:
      return

    others = [
      t for t in self.tracked_stracks + self.lost_stracks
      if self.frame_id - t.end_frame <= self.CROWDED_LOST_FRAMES
    ]

    if len(others) < 2:
      return

    matched = [(pool[i], detections[j]) for i, j in matches if not detections[j].occluded]

    if not matched:
      return

    others_xyxy = np.array([t.xyxy for t in others], dtype=np.float32)
    dets_xyxy = np.array([det.xyxy for _, det in matched], dtype=np.float32)

    # overlap relative to either box: another player inside a merged box, or a small box inside another player
    overlap = np.maximum(bbox_ioa(dets_xyxy, others_xyxy), bbox_ioa(others_xyxy, dets_xyxy).T)

    other_index = {id(t): k for k, t in enumerate(others)}

    for row, (track, _) in enumerate(matched):
      k = other_index.get(id(track))

      if k is not None:
        overlap[row, k] = 0.0  # the matched track itself

    for (_, det), crowded in zip(matched, overlap.max(axis=1) > self.occlusion_thresh):
      det.occluded = bool(crowded)

  def _second_association(self, strack_pool, u_track, detections_second, activated, refind, lost) -> None:
    """ByteTrack's IoU-only association of low-confidence detections, plus the kit colour veto."""
    r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]

    if r_tracked_stracks and detections_second:
      dists = matching.iou_distance(r_tracked_stracks, detections_second)
      color_sims, has_color = self._color_similarities(r_tracked_stracks, detections_second)
      dists[has_color & (color_sims < self.color_veto_thresh)] = 1.0
      matches, u_track, _ = matching.linear_assignment(dists, thresh=0.5)
      self._apply_matches(matches, r_tracked_stracks, detections_second, activated, refind)
    else:
      u_track = list(range(len(r_tracked_stracks)))

    for it in u_track:
      track = r_tracked_stracks[it]

      if track.state != TrackState.Lost:
        track.mark_lost()
        lost.append(track)

  @staticmethod
  def _color_similarities(tracks: list[PersonTrack], detections: list[PersonTrack]) -> tuple[np.ndarray, np.ndarray]:
    """Bhattacharyya coefficients (1 = same colours) between track and detection kit colours, and where both exist."""
    track_colors = [t.smooth_color for t in tracks]
    det_colors = [d.color for d in detections]
    has_color = (
      np.array([c is not None for c in track_colors])[:, None]
      & np.array([c is not None for c in det_colors])[None, :]
    )

    if not has_color.any():
      return np.zeros(has_color.shape, dtype=np.float32), has_color

    zeros = np.zeros(KIT_COLOR_BINS, dtype=np.float32)
    t = np.sqrt(np.stack([c if c is not None else zeros for c in track_colors]))
    d = np.sqrt(np.stack([c if c is not None else zeros for c in det_colors]))

    return t @ d.T, has_color

  def get_dists(self, tracks: list[PersonTrack], detections: list[PersonTrack]) -> np.ndarray:
    iou_dists = matching.iou_distance(tracks, detections)
    dists = matching.fuse_score(iou_dists, detections) if self.args.fuse_score else iou_dists

    if dists.size == 0:
      return dists

    has_reid = (
      np.array([t.smooth_feat is not None for t in tracks])[:, None]
      & np.array([d.curr_feat is not None for d in detections])[None, :]
    )
    reid_dists = matching.embedding_distance(tracks, detections) / 2.0 if has_reid.any() else np.ones(dists.shape)  # [0, 1]
    color_sims, has_color = self._color_similarities(tracks, detections)
    color_dists = 1.0 - color_sims

    appearance_dists = np.where(
      has_reid & has_color,
      0.5 * reid_dists + 0.5 * color_dists,
      np.where(has_reid, reid_dists, color_dists),
    )
    has_appearance = has_reid | has_color

    fused = np.where(
      has_appearance,
      (1.0 - self.appearance_weight) * dists + self.appearance_weight * appearance_dists,
      dists,
    )

    # appearance never lets boxes that are too far apart match: teammates look alike
    fused[iou_dists > (1.0 - self.proximity_thresh)] = 1.0

    # clearly different looking people must not be matched even if their boxes overlap
    fused[has_reid & (1.0 - 2.0 * reid_dists < self.appearance_veto_thresh)] = 1.0
    fused[has_color & (color_sims < self.color_veto_thresh)] = 1.0

    return fused


def create_person_tracker(reid_model: Path | str | None, config_path: Path = PERSON_TRACKER_CONFIG_PATH):
  config = YAML.load(config_path)

  if reid_model is not None and config.get("with_reid", False):
    config["model"] = str(reid_model)

  # an explicit device index is required, ONNX Runtime silently falls back to CPU for a bare "cuda" device
  config["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"

  return PersonTracker(SimpleNamespace(**config))
