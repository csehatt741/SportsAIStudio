from __future__ import annotations

import os

os.environ["KERAS_BACKEND"] = "torch"

import asyncio
import av
import base64
import cv2
import gc
import json
import logging
import numpy as np
import queue
import sys
import threading
import time
import torch
import traceback
import yt_dlp

from cachetools import TTLCache
from collections import defaultdict
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from datetime import datetime
from dotenv import load_dotenv
from enum import StrEnum
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from itertools import batched
from logging.handlers import RotatingFileHandler
from pathvalidate import sanitize_filename
from pydantic import BaseModel
from pathlib import Path
from rich.live import Live
from rich.markup import escape as escape_markup
from rich.text import Text
from typing import Annotated, Any, TextIO

from ultralytics.engine.results import Boxes
from ultralytics.utils.checks import check_imgsz

from sportsai_app import __version__, constants
from sportsai_app.agent.agent import Agent, AgentReply
from sportsai_app.common import optional_env_path
from sportsai_app.dashboard import DashboardState, ParamsState, VideoState, create_dashboard, create_logs_panel, create_params_panel, create_queues_panel, create_video_panel
from sportsai_app.person_tracker import PersonTracker, create_person_tracker
from sportsai_app.providers.match_data_provider import MatchDataProvider, PlayerDetails
from sportsai_app.providers.video_detections_provider import VideoDetectionsProvider
from sportsai_app.services.model_manager import ModelItemState, ModelManager, ModelRuntime, ModelsState
from sportsai_app.services.tensorrt_manager import (
  ModelTensorRtState,
  TensorRtEnvironmentState,
)
from sportsai_app.services.video_data_service import VideoDataService
from sportsai_app.types import Detection, FrameInfo, FramesPageInfo, HeaderInfo, MatchInfo, PlayerInfo, TeamInfo
from sportsai_app.inference.inference_model import InferenceModel
from sportsai_app.inference.inference_model_factory import create_inference_model
from sportsai_app.inference.yolo_detector import YoloDetector
from sportsai_model.manifest import ModelType
from sportsai_model.models.scene_class_model import SCENE_CLASS_INPUT_IMAGE, SCENE_CLASS_OUTPUT_CUT, SCENE_CLASS_OUTPUT_SCENE, SCENE_CLASS_SAMPLE_FPS, SCENE_CLASS_SEQUENCE_LENGTH, TRANSITION_SCENE_CUT_CLASSES, SceneClass, SceneCutClass, preprocess_scene_class_images
from sportsai_model.models.event_class_model import EVENT_CLASS_INPUT_IMAGE, EVENT_CLASS_OUTPUT_REPLAY, EVENT_CLASS_OUTPUT_SCORING, EVENT_CLASS_SAMPLE_FPS, EVENT_CLASS_SEQUENCE_LENGTH, preprocess_event_class_images
from sportsai_model.models.person_class_model import PERSON_CLASS_INPUT_AWAY, PERSON_CLASS_INPUT_HOME, PERSON_CLASS_INPUT_IMAGE, PERSON_CLASS_OUTPUT_JERSEY_NUM_VISIBLE, PERSON_CLASS_OUTPUT_SIDE, PERSON_CLASS_OUTPUT_TYPE, PersonClass, SideClass, preprocess_person_class_images
from sportsai_model.models.jersey_num_class_model import JERSEY_NUM_CLASS_INPUT_IMAGE, JERSEY_NUM_CLASS_OUTPUT_CONF, JERSEY_NUM_CLASS_OUTPUT_DIGIT_1, JERSEY_NUM_CLASS_OUTPUT_DIGIT_10, JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH, JERSEY_NUM_DIGIT_LENGTH_2_CLASS, JERSEY_NUM_REGION_DETECTION_IMAGE_SIZE, preprocess_jersey_num_class_images
from sportsai_model.types import PremierLeagueTeamClass, YOLO_Class

@dataclass
class Features:
  use_agent: bool

@dataclass
class SceneCut:
  cls: SceneCutClass
  conf: float

@dataclass
class Scene:
  cls: SceneClass
  conf: float

@dataclass
class Replay:
  cls: bool
  conf: float

@dataclass
class EventScoring:
  cls: bool
  conf: float

@dataclass
class Person:
  id: int | None
  type_cls: PersonClass | None
  type_conf: float | None
  team_cls: int | None
  team_conf: float | None
  player_jersey_num: int | None
  player_jersey_conf: float | None
  player_name: str | None
  bbox: tuple[int, int, int, int]

@dataclass
class Frame:
  id: int
  timestamp: float
  frame_id_increment: float
  image: np.ndarray
  prep_size: tuple[int, int]
  is_new_scene: bool | None = None
  scene_cut: SceneCut | None = None
  scene: Scene | None = None
  replay: Replay | None = None
  scoring: EventScoring | None = None
  people: list[Person] = field(default_factory=list)

  def to_frame_info(self):
    return FrameInfo(
      id=self.id,
      timestamp=self.timestamp,
      is_new_scene=self.is_new_scene if self.is_new_scene is not None else None,
      scene_cls=self.scene.cls if self.scene is not None else None,
      scene_conf=self.scene.conf if self.scene is not None else None,
      scene_cut_cls=self.scene_cut.cls if self.scene_cut is not None else None,
      scene_cut_conf=self.scene_cut.conf if self.scene_cut is not None else None,
      replay_cls=self.replay.cls if self.replay is not None else None,
      replay_conf=self.replay.conf if self.replay is not None else None,
      scoring_cls=self.scoring.cls if self.scoring is not None else None,
      scoring_conf=self.scoring.conf if self.scoring is not None else None,
      detections=[
        Detection(
          id=p.id,
          type_cls=p.type_cls,
          type_conf=p.type_conf,
          team_cls=p.team_cls,
          team_conf=p.team_conf,
          player_jersey_num=p.player_jersey_num,
          player_jersey_conf=p.player_jersey_conf,
          player_name=p.player_name,
          bbox=p.bbox,
        )
        for p in self.people
      ])

@dataclass
class FrameDetection:
  frame: Frame
  boxes: Boxes

@dataclass
class SceneClassFrameGroup:
  frame: Frame
  frames: list[Frame]

@dataclass
class EventClassFrameGroup:
  frame: Frame
  frames: list[Frame]

@dataclass
class JerseyNumRegionDetection:
  bbox: tuple[int, int, int, int]
  bbox_conf: float
  image: np.ndarray
  num: int | None = None
  num_conf: float | None = None

@dataclass
class JerseyNumDetection:
  visible: bool | None = None
  visible_conf: float | None = None
  regions: list[JerseyNumRegionDetection] | None = None
  num: int | None = None
  num_conf: float | None = None

@dataclass
class PersonDetection:
  id: int
  frame_id: int
  bbox: tuple[int, int, int, int]
  bbox_conf: float
  image: np.ndarray
  type_cls: PersonClass | None = None
  type_conf: float | None = None
  player_team_info: TeamInfo | None = None
  player_team_conf: float | None = None
  player_name: str | None = None
  player_jersey_num: JerseyNumDetection | None = None

@dataclass(kw_only=True)
class SceneClassBatch:
   frames: list[Frame]

@dataclass(kw_only=True)
class EventClassBatch:
   frames: list[Frame]

@dataclass(kw_only=True)
class PersonDetectionBatch:
   frames: list[Frame]
   person_detections: list[PersonDetection] = field(default_factory=list)

   def to_jersey_num_detection_batch(self, person_detections: dict[int, list[PersonDetection]], best_person_detections: list[PersonDetection]):
      return JerseyNumDetectionBatch(
        frames=self.frames,
        person_detections=person_detections,
        best_person_detections=best_person_detections,
      )

@dataclass(kw_only=True)
class JerseyNumDetectionBatch:
   frames: list[Frame]
   person_detections: dict[int, list[PersonDetection]]
   best_person_detections: list[PersonDetection]

   def to_jersey_num_class_batch(self, player_with_jersey_num_detections: list[PersonDetection]):
      return JerseyNumClassBatch(
        frames=self.frames,
        person_detections=self.person_detections,
        best_person_detections=self.best_person_detections,
        player_with_jersey_num_detections=player_with_jersey_num_detections
      )

@dataclass(kw_only=True)
class JerseyNumClassBatch(JerseyNumDetectionBatch):
  player_with_jersey_num_detections: list[PersonDetection]

  def to_process_detections_batch(self):
    return ProcessDetectionsBatch(frames=self.frames, person_detections=self.person_detections, best_person_detections=self.best_person_detections)

@dataclass(kw_only=True)
class ProcessDetectionsBatch:
  frames: list[Frame]
  person_detections: dict[int, list[PersonDetection]] = field(default_factory=dict)
  best_person_detections: list[PersonDetection] = field(default_factory=list)

@dataclass(kw_only=True)
class PersonMetadata:
  type_cls: int | None
  type_conf: float | None
  team_cls: int | None
  team_conf: float | None
  player_jersey_num: int | None
  player_jersey_conf: float | None
  player_name: str | None

class YouTubeVideoFormat(BaseModel):
  id: str
  title: str
  extension: str
  vcodec: str | None
  acodec: str | None
  note: str
  size: int
  url: str

class Video(BaseModel):
  is_file: bool
  url: str
  file_name: str
  home_team: str
  away_team: str

class PlayVideoClipAction(BaseModel):
  start: float
  end: float

class AgentChatResponse(BaseModel):
  message: str
  actions: list[PlayVideoClipAction]

  @staticmethod
  def from_agent_reply(reply: AgentReply):
    return AgentChatResponse(
      message=reply.message,
      actions=[PlayVideoClipAction(start=action.start, end=action.end) for action in reply.actions]
    )

class PlayerDetailsResponse(BaseModel):
  name: str
  team_name: str
  jersey_number: int
  country: str
  picture_url: str
  position: str
  height: int
  weight: int

  @staticmethod
  def from_player_details(player_details: PlayerDetails):
    return PlayerDetailsResponse(
      name=player_details.name,
      team_name=player_details.team_name,
      jersey_number=player_details.jersey_number,
      country=player_details.country,
      picture_url=player_details.picture_url,
      position=player_details.position,
      height=player_details.height,
      weight=player_details.weight,
    )

class Capabilities(BaseModel):
  agent: bool

  @staticmethod
  def from_features(features: Features):
    return Capabilities(agent=features.use_agent)

class ModelTensorRtResponse(BaseModel):
  status: str
  engine_file: str | None
  engine_path: str | None
  engine_size: int | None
  batch_size: int
  built_batch_size: int | None
  fp16: bool
  built_fp16: bool | None
  stale_reason: str | None = None
  error_message: str | None = None

  @staticmethod
  def from_model_tensorrt_state(state: ModelTensorRtState):
    return ModelTensorRtResponse(
      status=state.status.value,
      engine_file=state.engine_file,
      engine_path=state.engine_path,
      engine_size=state.engine_size,
      batch_size=state.batch_size,
      built_batch_size=state.built_batch_size,
      fp16=state.fp16,
      built_fp16=state.built_fp16,
      stale_reason=state.stale_reason,
      error_message=state.error_message,
    )

class TensorRtEnvironmentResponse(BaseModel):
  probed: bool
  probing: bool
  cuda_available: bool
  gpu_name: str | None
  tensorrt_installed: bool
  tensorrt_version: str | None
  exporting: bool
  error_message: str | None = None

  @staticmethod
  def from_tensorrt_env_state(state: TensorRtEnvironmentState):
    return TensorRtEnvironmentResponse(
      probed=state.probed,
      probing=state.probing,
      cuda_available=state.cuda_available,
      gpu_name=state.gpu_name,
      tensorrt_installed=state.tensorrt_installed,
      tensorrt_version=state.tensorrt_version,
      exporting=state.exporting,
      error_message=state.error_message,
    )

class ModelItemResponse(BaseModel):
  type: ModelType
  file_name: str
  resolved_path: str
  expected_size: int | None
  downloaded_bytes: int | None
  percent: float | None
  is_custom: bool
  status: str
  preferred_runtime: str
  active_runtime: str
  tensorrt: ModelTensorRtResponse
  error_message: str | None = None

  @staticmethod
  def from_model_item_state(item: ModelItemState):
    return ModelItemResponse(
      type=item.type,
      file_name=item.file_name,
      resolved_path=item.resolved_path,
      expected_size=item.expected_size,
      downloaded_bytes=item.downloaded_bytes,
      percent=item.percent,
      is_custom=item.is_custom,
      status=item.status.value,
      preferred_runtime=item.preferred_runtime.value,
      active_runtime=item.active_runtime.value,
      tensorrt=ModelTensorRtResponse.from_model_tensorrt_state(item.tensorrt),
      error_message=item.error_message,
    )

class ModelsStateResponse(BaseModel):
  manifest_version: str | None
  manifest_tag: str | None
  checking: bool
  downloading: bool
  all_ready: bool
  models: list[ModelItemResponse]
  tensorrt: TensorRtEnvironmentResponse
  error_message: str | None = None

  @staticmethod
  def from_models_state(state: ModelsState):
    return ModelsStateResponse(
      manifest_version=state.manifest_version,
      manifest_tag=state.manifest_tag,
      checking=state.checking,
      downloading=state.downloading,
      all_ready=state.all_ready,
      models=[ModelItemResponse.from_model_item_state(m) for m in state.models],
      tensorrt=TensorRtEnvironmentResponse.from_tensorrt_env_state(state.tensorrt),
      error_message=state.error_message,
    )

load_dotenv()

ENABLE_DASHBOARD = (os.getenv("ENABLE_DASHBOARD", str(sys.stdout.isatty())).lower() == "true")
MODELS_FOLDER = optional_env_path("MODEL_PATH", default=constants.PROJECT_ROOT / "models").resolve()
STATIC_FOLDER = optional_env_path("FRONTEND_DIST_PATH", default=constants.PACKAGE_ROOT / "static").resolve()
LOGS_FOLDER = optional_env_path("LOGS_PATH", default=constants.PROJECT_ROOT / "logs").resolve()
VIDEO_FOLDER = optional_env_path("VIDEO_PATH", default=constants.PROJECT_ROOT / "videos")
VIDEO_DETECTIONS_PATH = optional_env_path("VIDEO_DETECTIONS_PATH", default=constants.PROJECT_ROOT / "detections")
AGENT_OLLAMA_HOST = os.getenv("AGENT_OLLAMA_HOST")
SCENE_CLASS_QUEUE_SIZE = int(os.getenv("INFERENCE_SCENE_CLASS_QUEUE_SIZE", constants.DEFAULT_SCENE_CLASS_QUEUE_SIZE))
SCENE_CLASS_QUEUE_BATCH_SIZE = int(os.getenv("INFERENCE_SCENE_CLASS_QUEUE_BATCH_SIZE", constants.DEFAULT_SCENE_CLASS_QUEUE_BATCH_SIZE))
SCENE_CLASS_BATCH_SIZE = int(os.getenv("INFERENCE_SCENE_CLASS_BATCH_SIZE", constants.DEFAULT_SCENE_CLASS_BATCH_SIZE))
SCENE_CLASS_OVERLAP = int(os.getenv("INFERENCE_SCENE_CLASS_OVERLAP", constants.DEFAULT_SCENE_CLASS_OVERLAP))
SCENE_CLASS_MODEL = optional_env_path("INFERENCE_SCENE_CLASS_MODEL", parent=MODELS_FOLDER)
SCENE_CLASS_SCENE_MIN_CONFIDENCE = float(os.getenv("INFERENCE_SCENE_CLASS_SCENE_MIN_CONFIDENCE", constants.DEFAULT_SCENE_CLASS_SCENE_MIN_CONFIDENCE))
SCENE_CLASS_CUT_MIN_CONFIDENCE = float(os.getenv("INFERENCE_SCENE_CLASS_CUT_MIN_CONFIDENCE", constants.DEFAULT_SCENE_CLASS_CUT_MIN_CONFIDENCE))
EVENT_CLASS_QUEUE_SIZE = int(os.getenv("INFERENCE_EVENT_CLASS_QUEUE_SIZE", constants.DEFAULT_EVENT_CLASS_QUEUE_SIZE))
EVENT_CLASS_QUEUE_BATCH_SIZE = int(os.getenv("INFERENCE_EVENT_CLASS_QUEUE_BATCH_SIZE", constants.DEFAULT_EVENT_CLASS_QUEUE_BATCH_SIZE))
EVENT_CLASS_BATCH_SIZE = int(os.getenv("INFERENCE_EVENT_CLASS_BATCH_SIZE", constants.DEFAULT_EVENT_CLASS_BATCH_SIZE))
EVENT_CLASS_MARGINS = int(os.getenv("INFERENCE_EVENT_CLASS_MARGINS", constants.DEFAULT_EVENT_CLASS_MARGINS))
EVENT_CLASS_MODEL = optional_env_path("INFERENCE_EVENT_CLASS_MODEL", parent=MODELS_FOLDER)
EVENT_CLASS_SCORING_NMS_RADIUS = int(os.getenv("INFERENCE_EVENT_CLASS_SCORING_NMS_RADIUS", constants.DEFAULT_EVENT_CLASS_SCORING_NMS_RADIUS))
PERSON_DETECTION_QUEUE_SIZE = int(os.getenv("INFERENCE_PERSON_DETECTION_QUEUE_SIZE", constants.DEFAULT_PERSON_DETECTION_QUEUE_SIZE))
PERSON_DETECTION_BATCH_SIZE = int(os.getenv("INFERENCE_PERSON_DETECTION_BATCH_SIZE", constants.DEFAULT_PERSON_DETECTION_BATCH_SIZE))
PERSON_DETECTION_HALF_IMAGE_SIZE = (os.getenv("INFERENCE_PERSON_DETECTION_HALF_IMAGE_SIZE", str(constants.DEFAULT_PERSON_DETECTION_HALF_IMAGE_SIZE)).lower() == "true")
PERSON_DETECTION_MODEL = optional_env_path("INFERENCE_PERSON_DETECTION_MODEL", parent=MODELS_FOLDER)
PERSON_DETECTION_MIN_CONFIDENCE = float(os.getenv("INFERENCE_PERSON_DETECTION_MIN_CONFIDENCE", constants.DEFAULT_PERSON_DETECTION_MIN_CONFIDENCE))
PERSON_DETECTION_MAX_DETECTIONS = int(os.getenv("INFERENCE_PERSON_DETECTION_MAX_DETECTIONS", constants.DEFAULT_PERSON_DETECTION_MAX_DETECTIONS))
PERSON_TRACK_QUEUE_SIZE = int(os.getenv("INFERENCE_PERSON_TRACK_QUEUE_SIZE", constants.DEFAULT_PERSON_TRACK_QUEUE_SIZE))
PERSON_TRACK_BATCH_SIZE = int(os.getenv("INFERENCE_PERSON_TRACK_BATCH_SIZE", constants.DEFAULT_PERSON_TRACK_BATCH_SIZE))
PERSON_TRACK_REID_MODEL = optional_env_path("INFERENCE_PERSON_TRACK_REID_MODEL", parent=MODELS_FOLDER)
PERSON_CLASS_QUEUE_SIZE = int(os.getenv("INFERENCE_PERSON_CLASS_QUEUE_SIZE", constants.DEFAULT_PERSON_CLASS_QUEUE_SIZE))
PERSON_CLASS_BATCH_SIZE = int(os.getenv("INFERENCE_PERSON_CLASS_BATCH_SIZE", constants.DEFAULT_PERSON_CLASS_BATCH_SIZE))
PERSON_CLASS_MODEL = optional_env_path("INFERENCE_PERSON_CLASS_MODEL", parent=MODELS_FOLDER)
PERSON_CLASS_TYPE_MIN_CONFIDENCE = float(os.getenv("INFERENCE_PERSON_CLASS_TYPE_MIN_CONFIDENCE", constants.DEFAULT_PERSON_CLASS_TYPE_MIN_CONFIDENCE))
PERSON_CLASS_SIDE_MIN_CONFIDENCE = float(os.getenv("INFERENCE_PERSON_CLASS_SIDE_MIN_CONFIDENCE", constants.DEFAULT_PERSON_CLASS_SIDE_MIN_CONFIDENCE))
JERSEY_NUM_REGION_DETECTION_QUEUE_SIZE = int(os.getenv("INFERENCE_JERSEY_NUM_REGION_DETECTION_QUEUE_SIZE", constants.DEFAULT_JERSEY_NUM_REGION_DETECTION_QUEUE_SIZE))
JERSEY_NUM_REGION_DETECTION_BATCH_SIZE = int(os.getenv("INFERENCE_JERSEY_NUM_REGION_DETECTION_BATCH_SIZE", constants.DEFAULT_JERSEY_NUM_REGION_DETECTION_BATCH_SIZE))
JERSEY_NUM_REGION_DETECTION_MODEL = optional_env_path("INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL", parent=MODELS_FOLDER)
JERSEY_NUM_REGION_DETECTION_MIN_CONFIDENCE = float(os.getenv("INFERENCE_JERSEY_NUM_REGION_DETECTION_MIN_CONFIDENCE", constants.DEFAULT_JERSEY_NUM_REGION_DETECTION_MIN_CONFIDENCE))
JERSEY_NUM_REGION_DETECTION_MIN_WIDTH, JERSEY_NUM_REGION_DETECTION_MIN_HEIGHT = (
  tuple(int(x) for x in env_min_size.split(","))
  if (env_min_size := os.getenv("INFERENCE_JERSEY_NUM_REGION_DETECTION_MIN_SIZE"))
  else constants.DEFAULT_JERSEY_NUM_REGION_DETECTION_MIN_SIZE
)
JERSEY_NUM_CLASS_QUEUE_SIZE = int(os.getenv("INFERENCE_JERSEY_NUM_CLASS_QUEUE_SIZE", constants.DEFAULT_JERSEY_NUM_CLASS_QUEUE_SIZE))
JERSEY_NUM_CLASS_BATCH_SIZE = int(os.getenv("INFERENCE_JERSEY_NUM_CLASS_BATCH_SIZE", constants.DEFAULT_JERSEY_NUM_CLASS_BATCH_SIZE))
JERSEY_NUM_CLASS_MIN_CLASS_RESULTS = int(os.getenv("INFERENCE_JERSEY_NUM_CLASS_MIN_CLASS_RESULTS", constants.DEFAULT_JERSEY_NUM_CLASS_MIN_CLASS_RESULTS))
JERSEY_NUM_CLASS_MODEL = optional_env_path("INFERENCE_JERSEY_NUM_CLASS_MODEL", parent=MODELS_FOLDER)
JERSEY_NUM_CLASS_DIGIT_10_MIN_CONFIDENCE = float(os.getenv("INFERENCE_JERSEY_NUM_CLASS_DIGIT_10_MIN_CONFIDENCE", constants.DEFAULT_JERSEY_NUM_CLASS_DIGIT_10_MIN_CONFIDENCE))
JERSEY_NUM_CLASS_DIGIT_1_MIN_CONFIDENCE = float(os.getenv("INFERENCE_JERSEY_NUM_CLASS_DIGIT_1_MIN_CONFIDENCE", constants.DEFAULT_JERSEY_NUM_CLASS_DIGIT_1_MIN_CONFIDENCE))
JERSEY_NUM_CLASS_DIGIT_LENGTH_MIN_CONFIDENCE = float(os.getenv("INFERENCE_JERSEY_NUM_CLASS_DIGIT_LENGTH_MIN_CONFIDENCE", constants.DEFAULT_JERSEY_NUM_CLASS_DIGIT_LENGTH_MIN_CONFIDENCE))
JERSEY_NUM_CLASS_MIN_CONFIDENCE = float(os.getenv("INFERENCE_JERSEY_NUM_CLASS_MIN_CONFIDENCE", constants.DEFAULT_JERSEY_NUM_CLASS_MIN_CONFIDENCE))
PROCESS_DETECTIONS_QUEUE_SIZE = int(os.getenv("INFERENCE_PROCESS_DETECTIONS_QUEUE_SIZE", constants.DEFAULT_PROCESS_DETECTIONS_QUEUE_SIZE))

if not( 0 < SCENE_CLASS_OVERLAP < SCENE_CLASS_SEQUENCE_LENGTH):
  raise ValueError(f"'INFERENCE_SCENE_CLASS_OVERLAP' must be greather than 0 and less than {SCENE_CLASS_SEQUENCE_LENGTH}")

if not( 0 < EVENT_CLASS_MARGINS < EVENT_CLASS_SEQUENCE_LENGTH / 2):
  raise ValueError(f"'INFERENCE_EVENT_CLASS_MARGINS' must be greather than 0 and less than {EVENT_CLASS_SEQUENCE_LENGTH}")

if not (0 < EVENT_CLASS_SCORING_NMS_RADIUS):
  raise ValueError("'INFERENCE_EVENT_CLASS_SCORING_NMS_RADIUS' must be greather than 0")

DASHBOARD_REFRESH_PER_SECOND = 1

_app_logger = logging.getLogger("sportsai_app")
if not ENABLE_DASHBOARD and not _app_logger.handlers:
  _stdout_handler = logging.StreamHandler(sys.stdout)
  _stdout_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
  _app_logger.addHandler(_stdout_handler)
  _app_logger.setLevel(logging.INFO)
  _app_logger.propagate = False

CLIENT_ADDRESS = os.getenv("CLIENT_ADDRESS")
COOKIE_FILE = os.getenv("COOKIE_FILE")

SHOW_PERFORMANCE_METRICS = (os.getenv("INFERENCE_SHOW_PERFORMANCE_METRICS", "False").lower() == "true")
SAVE_DETECTED_PERSON_INFO_FOLDER = optional_env_path("INFERENCE_SAVE_DETECTED_PERSON_INFO_PATH")
SAVE_DETECTED_PERSON_INFO = (
  os.getenv("INFERENCE_SAVE_DETECTED_PERSON_INFO", "False").lower() == "true"
  and SAVE_DETECTED_PERSON_INFO_FOLDER is not None
)
SAVED_IMAGES = int(os.getenv("INFERENCE_SAVED_IMAGES", "0"))
SAVE_IMAGES_FOLDER = optional_env_path("INFERENCE_SAVE_IMAGES_PATH")
SAVE_SCENE_IMAGES = (
  os.getenv("INFERENCE_SAVE_SCENE_IMAGES", "False").lower() == "true"
  and SAVE_IMAGES_FOLDER is not None
)
SAVE_EVENT_IMAGES = (
  os.getenv("INFERENCE_SAVE_EVENT_IMAGES", "False").lower() == "true"
  and SAVE_IMAGES_FOLDER is not None
)
SAVE_PERSON_IMAGES = (
  os.getenv("INFERENCE_SAVE_PERSON_IMAGES", "False").lower() == "true"
  and SAVE_IMAGES_FOLDER is not None
)
SAVE_JERSEY_NUM_IMAGES = (
  os.getenv("INFERENCE_SAVE_JERSEY_NUM_IMAGES", "False").lower() == "true"
  and SAVE_IMAGES_FOLDER is not None
)

SCENE_CLASS_STRIDE = SCENE_CLASS_SEQUENCE_LENGTH - SCENE_CLASS_OVERLAP
SCENE_CLASS_FRAMES_BATCH_SIZE = (SCENE_CLASS_BATCH_SIZE - 1) * SCENE_CLASS_STRIDE + SCENE_CLASS_SEQUENCE_LENGTH

EVENT_CLASS_OVERLAP = EVENT_CLASS_MARGINS * 2
EVENT_CLASS_STRIDE = EVENT_CLASS_SEQUENCE_LENGTH - EVENT_CLASS_OVERLAP
EVENT_CLASS_FRAMES_BATCH_SIZE = (EVENT_CLASS_BATCH_SIZE - 1) * EVENT_CLASS_STRIDE + EVENT_CLASS_SEQUENCE_LENGTH

MIN_CLASS_RESULTS = 0
MAX_LOG_ENTRY_COUNT = 50

PERSON_PLAYER_HOME_COLOR = (0, 0, 255)
PERSON_PLAYER_AWAY_COLOR = (255, 0, 0)
PERSON_REFEREE_COLOR = (0, 0, 0)
PERSON_OTHER_COLOR = (128, 0, 128)

TEAM_CLASSES = list(PremierLeagueTeamClass)
FEATURES = Features(
  use_agent = bool(AGENT_OLLAMA_HOST and AGENT_OLLAMA_HOST.strip())
)

proxy: str = None
match_data_provider = MatchDataProvider()
detections_file: TextIO = None

class QueueNames(StrEnum):
  SceneClass = "scene_class"
  EventClass = "event_class"
  PersonDetection = "person_detection"
  PersonTrack = "person_track"
  PersonClass = "person_class"
  JereseyNumRegionDetection = "jersey_num_region_detection"
  JereseyNumClass = "jersey_num_class"
  ProcessDetections = "process_detections"

scene_class_queue: queue.Queue[SceneClassBatch | None] = queue.Queue(maxsize=SCENE_CLASS_QUEUE_SIZE)
event_class_queue: queue.Queue[EventClassBatch | None] = queue.Queue(maxsize=EVENT_CLASS_QUEUE_SIZE)
person_detection_queue: queue.Queue[PersonDetectionBatch | None] = queue.Queue(maxsize=PERSON_DETECTION_QUEUE_SIZE)
person_track_queue: queue.Queue[list[FrameDetection] | None] = queue.Queue(maxsize=PERSON_TRACK_QUEUE_SIZE)
person_class_queue: queue.Queue[PersonDetectionBatch | None] = queue.Queue(maxsize=PERSON_CLASS_QUEUE_SIZE)
jersey_num_region_detection_queue: queue.Queue[JerseyNumDetectionBatch | None] = queue.Queue(maxsize=JERSEY_NUM_REGION_DETECTION_QUEUE_SIZE)
jersey_num_class_queue: queue.Queue[JerseyNumClassBatch | None] = queue.Queue(maxsize=JERSEY_NUM_CLASS_QUEUE_SIZE)
process_detections_queue: queue.Queue[ProcessDetectionsBatch | None] = queue.Queue(maxsize=PROCESS_DETECTIONS_QUEUE_SIZE)

QUEUES = {
  QueueNames.SceneClass: scene_class_queue,
  QueueNames.EventClass: event_class_queue,
  QueueNames.PersonDetection: person_detection_queue,
  QueueNames.PersonTrack: person_track_queue,
  QueueNames.PersonClass: person_class_queue,
  QueueNames.JereseyNumRegionDetection: jersey_num_region_detection_queue,
  QueueNames.JereseyNumClass: jersey_num_class_queue,
  QueueNames.ProcessDetections: process_detections_queue,
}

class_results_cache = TTLCache(maxsize=10000, ttl=600)
frame_batch_counter = 0

def add_log_entry(message: str):
  if ENABLE_DASHBOARD:
    dashboard_state.logs.insert(0, f"[grey50]{datetime.now().strftime('%H:%M:%S')}[/] - {message}")

    if len(dashboard_state.logs) > MAX_LOG_ENTRY_COUNT:
      dashboard_state.logs = dashboard_state.logs[:MAX_LOG_ENTRY_COUNT]
  else:
    _app_logger.info(Text.from_markup(message).plain)

model_manager = ModelManager(
  on_log=add_log_entry,
)
model_manager.initialise(
  models_dir=MODELS_FOLDER,
  model_overrides={
    ModelType.SCENE_CLASS: SCENE_CLASS_MODEL,
    ModelType.EVENT_CLASS: EVENT_CLASS_MODEL,
    ModelType.PERSON_DETECTION: PERSON_DETECTION_MODEL,
    ModelType.PERSON_TRACK: PERSON_TRACK_REID_MODEL,
    ModelType.PERSON_CLASS: PERSON_CLASS_MODEL,
    ModelType.JERSEY_NUM_REGION_DETECTION: JERSEY_NUM_REGION_DETECTION_MODEL,
    ModelType.JERSEY_NUM_CLASS: JERSEY_NUM_CLASS_MODEL,
  },
  batch_sizes={
    ModelType.SCENE_CLASS: SCENE_CLASS_BATCH_SIZE,
    ModelType.EVENT_CLASS: EVENT_CLASS_BATCH_SIZE,
    ModelType.PERSON_DETECTION: PERSON_DETECTION_BATCH_SIZE,
    ModelType.PERSON_TRACK: PERSON_TRACK_BATCH_SIZE,
    ModelType.PERSON_CLASS: PERSON_CLASS_BATCH_SIZE,
    ModelType.JERSEY_NUM_REGION_DETECTION: JERSEY_NUM_REGION_DETECTION_BATCH_SIZE,
    ModelType.JERSEY_NUM_CLASS: JERSEY_NUM_CLASS_BATCH_SIZE,
  },
)

SCENE_CLASS_SCENE_THRESHOLDS = model_manager.model_thresholds[ModelType.SCENE_CLASS][SCENE_CLASS_OUTPUT_SCENE]
SCENE_CLASS_CUT_THRESHOLDS = model_manager.model_thresholds[ModelType.SCENE_CLASS][SCENE_CLASS_OUTPUT_CUT]
EVENT_CLASS_REPLAY_THRESHOLD = model_manager.model_thresholds[ModelType.EVENT_CLASS][EVENT_CLASS_OUTPUT_REPLAY]
EVENT_CLASS_SCORING_THRESHOLD = model_manager.model_thresholds[ModelType.EVENT_CLASS][EVENT_CLASS_OUTPUT_SCORING]
PERSON_CLASS_TYPE_THRESHOLDS = model_manager.model_thresholds[ModelType.PERSON_CLASS][PERSON_CLASS_OUTPUT_TYPE]
PERSON_CLASS_SIDE_THRESHOLDS = model_manager.model_thresholds[ModelType.PERSON_CLASS][PERSON_CLASS_OUTPUT_SIDE]
PERSON_CLASS_JERSEY_NUM_VISIBLE_THRESHOLD = model_manager.model_thresholds[ModelType.PERSON_CLASS][PERSON_CLASS_OUTPUT_JERSEY_NUM_VISIBLE]
JERSEY_NUM_CLASS_DIGIT_10_MODEL_THRESHOLDS = model_manager.model_thresholds[ModelType.JERSEY_NUM_CLASS][JERSEY_NUM_CLASS_OUTPUT_DIGIT_10]
JERSEY_NUM_CLASS_DIGIT_1_MODEL_THRESHOLDS = model_manager.model_thresholds[ModelType.JERSEY_NUM_CLASS][JERSEY_NUM_CLASS_OUTPUT_DIGIT_1]
JERSEY_NUM_CLASS_DIGIT_LENGTH_MODEL_THRESHOLDS = model_manager.model_thresholds[ModelType.JERSEY_NUM_CLASS][JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH]

models_lock = threading.Lock()
person_detection_model: YoloDetector | None = None
jersey_num_region_detection_model: YoloDetector | None = None
scene_class_model: InferenceModel | None = None
event_class_model: InferenceModel | None = None
person_class_model: InferenceModel | None = None
jersey_num_class_model: InferenceModel | None = None

person_tracker: PersonTracker | None = None
person_ids_by_track_id: dict[int, int] = {}
next_person_id = 1

agent: Agent = None

METRIC_CACHE_TTL = 5
decode_video_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
classify_scene_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
classify_event_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
detect_people_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
track_people_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
classify_people_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
detect_jersey_num_region_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
classify_jersey_num_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)
process_detections_fps_cache = TTLCache(maxsize=100, ttl=METRIC_CACHE_TTL)

is_processing_video = False
analysis_video_detections_provider: VideoDetectionsProvider = None
analyse_video_threads = []

MIN_TARGET_RATIO = 1.1
MAX_TARGET_RATIO = 1.3
MIN_FRAME_ID_INCREMENT = 1.0
MAX_FRAME_ID_INCREMENT = 2.0
FRAME_ID_INCREMENT_CHANGE = 0.1
extract_video_frame_id_increment: float = None
classify_scenes_next_frame_id: float = None
classify_scenes_frame_id_increment: float = None
classify_events_next_frame_id: float = None
classify_events_frame_id_increment: float = None

dashboard_state = DashboardState()

video_analysis_stop_event = threading.Event()
video_analysis_stopped_event = threading.Event()
video_analysis_finished_event = threading.Event()
shutdown_event = threading.Event()

@asynccontextmanager
async def lifespan(app: FastAPI):
  # Startup
  update_all_queue_state()

  threading.Thread(
    target=model_manager.inspect,
    kwargs={"force": False},
    daemon=True,
    name="model_inspect_startup",
  ).start()

  if ENABLE_DASHBOARD:
    dashboard_thread = threading.Thread(
      target=dashboard_worker,
      daemon=True,
      name="dashboard_worker"
    )

    dashboard_thread.start()
  yield
  # Shutdown
  shutdown_event.set()
  model_manager.close_export_log_streams()
  model_manager.cancel_ensure(wait=True, timeout=5.0)
  model_manager.cancel_export(wait=True, timeout=5.0)

  if is_processing_video:
    video_analysis_stop_event.set()

    await asyncio.to_thread(video_analysis_stopped_event.wait)

app = FastAPI(lifespan=lifespan)

if CLIENT_ADDRESS:
  app.add_middleware(
    CORSMiddleware,
    allow_origins=[ CLIENT_ADDRESS ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
  )

_error_logger: logging.Logger | None = None

def _get_error_logger() -> logging.Logger:
  global _error_logger
  if _error_logger is not None:
    return _error_logger

  LOGS_FOLDER.mkdir(parents=True, exist_ok=True)
  logger = logging.getLogger("sportsai_app.errors")
  logger.setLevel(logging.ERROR)
  logger.propagate = False

  if not logger.handlers:
    handler = RotatingFileHandler(
      LOGS_FOLDER / "error.log",
      maxBytes=5 * 1024 * 1024,
      backupCount=3,
      encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)

  _error_logger = logger
  return logger

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
  tb = traceback.extract_tb(exc.__traceback__)
  location = f" ({Path(tb[-1].filename).name}:{tb[-1].lineno} in {tb[-1].name})" if tb else ""
  summary = escape_markup(f"{request.method} {request.url.path} -> {type(exc).__name__}: {exc}{location}")
  add_log_entry(f"[red]{summary}[/red]")

  client_host = request.client.host if request.client else "unknown"
  _get_error_logger().error(
    "Unhandled exception on %s %s (client=%s)",
    request.method,
    request.url,
    client_host,
    exc_info=(type(exc), exc, exc.__traceback__),
  )

  return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

@app.get("/health")
def get_health():
  return {"status": "ok", "version": __version__}

@app.get("/video/formats")
async def get_youtube_video_formats(url: str) -> list[YouTubeVideoFormat]:
  ydl_opts = {
    "cookiefile": COOKIE_FILE,
    "js_runtimes": {"node": {}},
    "listformats": True,
    "proxy": f"https://{proxy}" if proxy is not None else None
  }

  with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(url, download=False)
    return [
      YouTubeVideoFormat(
        id=fmt.get("format_id"),
        title=info.get("title"),
        extension=fmt.get("ext"),
        vcodec=fmt.get("vcodec"),
        acodec=fmt.get("acodec"),
        note=fmt.get("format"),
        size=get_file_size(info, fmt),
        url=fmt.get("url"),
      )
      for fmt in info.get("formats", [])
      if fmt.get("vcodec") != "none" and is_video_size_supported(fmt.get("width"), fmt.get("height"))
    ]

def is_video_size_supported(video_width: int, video_height: int):
  for supported_width, supported_height in constants.SUPPORTED_VIDEO_SIZES:
    if video_width == supported_width and video_height == supported_height:
      return True

  return False

def get_file_size(info: dict[str, Any], fmt: dict[str, Any]):
  if fmt.get("filesize"):
    return fmt.get("filesize")
  elif fmt.get("filesize_approx"):
    return fmt.get("filesize_approx")
  elif info.get("duration") and fmt.get("tbr"):
    return int(info.get("duration") * fmt.get("tbr") * 1000 / 8)
    
@app.post("/video/formats/{video_format_id}/download")
async def download_video(video_format_id: str, url: Annotated[str, Body()]) -> None:
  ydl_opts = {
    "cookiefile": COOKIE_FILE,
    "js_runtimes": {"node": {}},
    "format": video_format_id,
    "proxy": f"https://{proxy}" if proxy is not None else None
  }

  with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.download([url])
    return [YouTubeVideoFormat(id=format["format_id"], vcodec=format["vcodec"], note=format["format"], size=format["filesize"], url=format["url"]) for format in info["formats"] if format["vcodec"] != "none" and "filesize" in format]

@app.post("/video/analyse")
async def analyse_video(
  video: Annotated[Video, Body()],
  is_adaptive: Annotated[bool, Query(alias="adaptive")] = False,
):
  if video.is_file:
      video_file = search_video_file(video.file_name)
  
      if video_file is None:
        raise HTTPException(status_code=404, detail="Video file does not exist")

  if is_processing_video:
    raise HTTPException(status_code=409, detail="Video analysis is already running")

  if model_manager.is_downloading():
    raise HTTPException(status_code=409, detail="Models are currently being downloaded")

  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="Models are currently being exported to TensorRT")

  if not model_manager.are_all_models_ready():
    raise HTTPException(status_code=503, detail="Required models are not available on disk")

  await process_video(video, is_adaptive)

@app.get("/video/{file_name}/detections")
async def get_video_detections(
  file_name: str,
  cursor: Annotated[str | None, Query()] = None,
  from_timestamp: Annotated[float | None, Query(alias="from")] = None,
  frames_count: Annotated[int, Query(alias="framesCount", ge=1, le=500)] = 100,
):
  video_detections_file_path = get_video_detections_file_path(file_name)
  
  if not video_detections_file_path.exists():
    raise HTTPException(status_code=404, detail="no video detections")

  detections_provider = VideoDetectionsProvider(video_detections_file_path)
  from_position = int(base64.b64decode(cursor).decode()) if cursor is not None else None

  frames: list[FrameInfo] = []
  next_frame_position = from_position
  next_page_position: int = None

  with closing(detections_provider.get_detected_frames(from_position, from_timestamp)) as frames_generator:
    for frame, next_frame_position in frames_generator:
      frames.append(frame)

      if len(frames) == frames_count:
        next_page_position = next_frame_position
        break

  if is_processing_video:
    next_page_position = next_frame_position

  next_cursor = (
    base64.b64encode(
      str(next_page_position).encode()
    ).decode()
    if next_page_position is not None
    else None
  )

  return FramesPageInfo(frames=frames, next_cursor=next_cursor)

@app.get("/players/{player_id}")
async def get_player_details(player_id: int):
  player_details = await match_data_provider.get_player_details(season=2025, player_id=player_id)

  return PlayerDetailsResponse.from_player_details(player_details)

@app.post("/video/{file_name}/agent/chat")
async def agent_chat(file_name: str, message: Annotated[str, Body(embed=True)]) -> AgentChatResponse:
  global agent

  if not FEATURES.use_agent:
    raise HTTPException(status_code=503, detail="Agent is not configured")

  if agent is None or agent.video_file_name != file_name:
    video_detections_file_path = get_video_detections_file_path(file_name)
      
    if not video_detections_file_path.exists():
      raise HTTPException(status_code=404, detail="no video detections")
    
    with open(video_detections_file_path, "r", encoding="utf-8") as detections_file:
      line = detections_file.readline()
      header_info = HeaderInfo.model_validate(json.loads(line))

    video_data_service = VideoDataService(video_detections_file_path, is_processing_video)

    match_info = await match_data_provider.get_match_info(season=2025, home_team_name=header_info.match.home.name, away_team_name=header_info.match.away.name)

    agent = Agent(
      video_file_name=file_name,
      match_info=match_info,
      host=AGENT_OLLAMA_HOST,
      find_video_detected_events=video_data_service.find_video_detected_events,
    )

  reply = await agent.chat(message)

  return AgentChatResponse.from_agent_reply(reply)

@app.post("/video/analysis/stop")
async def stop_video_analysis():
  if is_processing_video:
    video_analysis_stop_event.set()

    await asyncio.to_thread(video_analysis_stopped_event.wait)

  video_analysis_stopped_event.clear()

  add_log_entry("[yellow]Video analysis stopped[/yellow]")

@app.get("/capabilities")
def get_capabilities() -> Capabilities:
  return Capabilities.from_features(FEATURES)

@app.get("/models")
def get_models() -> ModelsStateResponse:
  models_state = model_manager.get_state(ensure_inspected=True)

  return ModelsStateResponse.from_models_state(models_state)

@app.post("/models/check")
def check_models(force: Annotated[bool, Query()] = False) -> ModelsStateResponse:
  models_state = model_manager.inspect(force)

  return ModelsStateResponse.from_models_state(models_state)

@app.post("/models/ensure", status_code=202)
def ensure_models():
  if is_processing_video:
    raise HTTPException(status_code=409, detail="Cannot download models while video analysis is running")

  if model_manager.is_downloading():
    raise HTTPException(status_code=409, detail="Model download is already in progress")

  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="Cannot download models while TensorRT export is in progress")

  model_manager.start_ensure()

@app.post("/models/ensure/cancel")
def cancel_models_download():
  model_manager.cancel_ensure()

@app.post("/models/export/tensorrt", status_code=202)
def export_models_tensorrt(
  model_types: Annotated[list[ModelType] | None, Body()] = None,
):
  if is_processing_video:
    raise HTTPException(status_code=409, detail="Cannot export models to TensorRT while video analysis is running")

  if model_manager.is_downloading():
    raise HTTPException(status_code=409, detail="Cannot export models to TensorRT while models are being downloaded")

  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="TensorRT export is already in progress")

  try:
    started = model_manager.start_export_tensorrt(model_types=model_types)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc

  if not started:
    raise HTTPException(status_code=409, detail="A model operation is already in progress")

@app.post("/models/export/cancel")
def cancel_models_tensorrt_export():
  model_manager.cancel_export()

@app.get("/models/export/logs/stream")
async def stream_export_logs(request: Request):
  loop = asyncio.get_running_loop()
  initial_lines, log_queue = model_manager.subscribe_export_logs(loop)

  async def event_generator():
    try:
      yield "event: reset\ndata: {}\n\n"
      for line in initial_lines:
        if await request.is_disconnected():
          return
        yield f"event: log\ndata: {json.dumps({'line': line})}\n\n"

      while not shutdown_event.is_set():
        if await request.is_disconnected():
          return
        try:
          item = await asyncio.wait_for(log_queue.get(), timeout=15.0)
        except asyncio.TimeoutError:
          yield ": keepalive\n\n"
          continue

        if item is None:
          return

        event_name = item.get("event", "log")
        if event_name == "reset":
          yield "event: reset\ndata: {}\n\n"
        else:
          yield f"event: log\ndata: {json.dumps({'line': item.get('line', '')})}\n\n"
    except asyncio.CancelledError:
      return
    finally:
      model_manager.unsubscribe_export_logs(loop, log_queue)

  return StreamingResponse(
    event_generator(),
    media_type="text/event-stream",
    headers={
      "Cache-Control": "no-cache",
      "Connection": "keep-alive",
      "X-Accel-Buffering": "no",
    },
  )

@app.put("/models/{model_type}/tensorrt/fp16")
def set_model_tensorrt_fp16(
  model_type: ModelType,
  fp16: Annotated[bool, Body()],
) -> ModelsStateResponse:
  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="Cannot change TensorRT precision while export is in progress")

  try:
    models_state = model_manager.set_tensorrt_fp16(model_type, fp16)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc
  except RuntimeError as exc:
    raise HTTPException(status_code=409, detail=str(exc)) from exc

  return ModelsStateResponse.from_models_state(models_state)

@app.put("/models/{model_type}/runtime")
def set_model_runtime(
  model_type: ModelType,
  runtime: Annotated[ModelRuntime, Body()],
) -> ModelsStateResponse:
  if is_processing_video:
    raise HTTPException(status_code=409, detail="Cannot change model runtime while video analysis is running")

  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="Cannot change model runtime while TensorRT export is in progress")

  try:
    models_state = model_manager.set_model_runtime(model_type, runtime)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc
  except RuntimeError as exc:
    raise HTTPException(status_code=409, detail=str(exc)) from exc

  return ModelsStateResponse.from_models_state(models_state)

@app.delete("/models/{model_type}/runtimes/tensorrt")
def delete_model_tensorrt_engine(model_type: ModelType) -> ModelsStateResponse:
  if is_processing_video:
    raise HTTPException(status_code=409, detail="Cannot delete TensorRT engine while video analysis is running")

  if model_manager.is_downloading():
    raise HTTPException(status_code=409, detail="Cannot delete TensorRT engine while models are being downloaded")

  if model_manager.is_exporting():
    raise HTTPException(status_code=409, detail="Cannot delete TensorRT engine while TensorRT export is in progress")

  try:
    models_state = model_manager.delete_tensorrt_engine(model_type)
  except ValueError as exc:
    raise HTTPException(status_code=400, detail=str(exc)) from exc
  except RuntimeError as exc:
    raise HTTPException(status_code=409, detail=str(exc)) from exc

  return ModelsStateResponse.from_models_state(models_state)

if STATIC_FOLDER.exists():
  INDEX_PATH = STATIC_FOLDER / "index.html"
  ASSETS_FOLDER = STATIC_FOLDER / "assets"

  app.mount("/assets", StaticFiles(directory=ASSETS_FOLDER), name="assets")

  @app.get("/{full_path:path}", include_in_schema=False)
  def serve_frontend(full_path: str):
    if full_path:
      candidate = (STATIC_FOLDER / full_path).resolve()
      if candidate.is_file() and candidate.is_relative_to(STATIC_FOLDER):
        return FileResponse(candidate)
    return FileResponse(INDEX_PATH)

def search_video_file(file_name: str):
  video_file_paths = VIDEO_FOLDER.rglob(file_name)

  video_file_path = next(video_file_paths, None)

  if video_file_path is None:
      return None

  if next(video_file_paths, None) is not None:
      return None 

  return video_file_path

async def process_video(video: Video, is_adaptive: bool):
  global is_processing_video
  global analysis_video_detections_provider
  global analyse_video_threads

  video_analysis_stopped_event.clear()
  is_processing_video = True
  
  try:
    VIDEO_DETECTIONS_PATH.mkdir(parents=True, exist_ok=True)

    video_detections_file_path = get_video_detections_file_path(video.file_name)
    analysis_video_detections_provider = VideoDetectionsProvider(video_detections_file_path)

    header_info: HeaderInfo

    if not video_detections_file_path.exists():
      with open(video_detections_file_path, "w", encoding="utf-8") as f:
        match_info = await match_data_provider.get_match_info(season=2025, home_team_name=video.home_team, away_team_name=video.away_team)

        header_info = HeaderInfo(
          match=MatchInfo(
            home=TeamInfo(cls=TEAM_CLASSES.index(match_info.home.cls), name=str(match_info.home.cls), squad={player.shirt_number: PlayerInfo(id=player.id, name=player.name) for player in match_info.home.players}),
            away=TeamInfo(cls=TEAM_CLASSES.index(match_info.away.cls), name=str(match_info.away.cls), squad={player.shirt_number: PlayerInfo(id=player.id, name=player.name) for player in match_info.away.players})
          )
        )
        data = header_info.model_dump(by_alias=True, exclude_none=True)
        line = json.dumps(data, separators=(',', ':')) + "\n"
        f.write(line)
    else:
      with open(video_detections_file_path, "r", encoding="utf-8") as detections_file:
        line = detections_file.readline()
        header_info = HeaderInfo.model_validate(json.loads(line))

    await asyncio.to_thread(load_models)
  except Exception:
    is_processing_video = False
    video_analysis_stopped_event.set()
    raise

  extractor_thread = threading.Thread(
    target=extract_images_worker,
    args=(video,),
    daemon=True,
    name="extract_images_worker"
  )

  scene_class_thread = threading.Thread(
    target=classify_scenes_worker,
    args=(video_detections_file_path,),
    daemon=True,
    name="classify_scenes_worker"
  )

  event_class_thread = threading.Thread(
    target=classify_events_worker,
    args=(video_detections_file_path,),
    daemon=True,
    name="classify_events_worker"
  )

  person_detect_thread = threading.Thread(
    target=detect_people_worker,
    daemon=True,
    name="detect_people_worker"
  )

  person_track_thread = threading.Thread(
    target=track_people_worker,
    daemon=True,
    name="track_people_worker"
  )

  person_class_thread = threading.Thread(
    target=classify_people_worker,
    args=(header_info.match, video_detections_file_path,),
    daemon=True,
    name="classify_people_worker"
  )

  jesrey_num_detect_thread = threading.Thread(
    target=detect_jersey_num_region_worker,
    daemon=True,
    name="detect_jersey_num_region_worker"
  )

  jesrey_num_class_thread = threading.Thread(
    target=classify_jersey_num_worker,
    args=(video_detections_file_path,),
    daemon=True,
    name="classify_jersey_num_worker"
  )

  detection_process_thread = threading.Thread(
    target=process_detections_worker,
    args=(video_detections_file_path,),
    daemon=True,
    name="process_detections_worker"
  )

  analysis_parameters_thread = threading.Thread(
    target=adjust_analysis_parameters_worker,
    daemon=True,
    name="adjust_analysis_parameters_worker"
  )

  analysis_cleanup_thread = threading.Thread(
    target=video_analysis_cleanup_worker,
    daemon=True,
    name="video_analysis_cleanup_worker"
  )

  extractor_thread.start()
  scene_class_thread.start()
  event_class_thread.start()
  person_detect_thread.start()
  person_track_thread.start()
  person_class_thread.start()
  jesrey_num_detect_thread.start()
  jesrey_num_class_thread.start()
  detection_process_thread.start()

  analyse_video_threads = [
    extractor_thread,
    scene_class_thread,
    event_class_thread,
    person_detect_thread,
    person_track_thread,
    person_class_thread,
    jesrey_num_detect_thread,
    jesrey_num_class_thread,
    detection_process_thread,
  ]

  if is_adaptive:
    analysis_parameters_thread.start()

    analyse_video_threads.append(analysis_parameters_thread)

  analysis_cleanup_thread.start()

def extract_images_worker(video: Video):
  global extract_video_frame_id_increment
  global classify_scenes_next_frame_id
  global classify_scenes_frame_id_increment
  global classify_events_next_frame_id
  global classify_events_frame_id_increment

  extract_video_frame_id_increment = MIN_FRAME_ID_INCREMENT

  video_path_or_url = search_video_file(video.file_name) if video.is_file else video.url
  container = av.open(video_path_or_url)
  video_stream = container.streams.video[0]

  classify_scenes_frame_id_increment = float(video_stream.average_rate) / SCENE_CLASS_SAMPLE_FPS
  classify_events_frame_id_increment = float(video_stream.average_rate) / EVENT_CLASS_SAMPLE_FPS

  dashboard_state.video = create_video_state(video.file_name, video_stream)
  dashboard_state.params = ParamsState(extract_video_frame_id_increment)

  last_detected_frame = analysis_video_detections_provider.get_last_detected_frame()

  if last_detected_frame is not None:
    container.seek(int(last_detected_frame.timestamp / video_stream.time_base), stream=video_stream)

  prep_height = video_stream.height // 2 if PERSON_DETECTION_HALF_IMAGE_SIZE else video_stream.height
  prep_width = video_stream.width // 2 if PERSON_DETECTION_HALF_IMAGE_SIZE else video_stream.width
  prep_size = check_imgsz((prep_height, prep_width))

  current_frame_id = last_detected_frame.id + 1 if last_detected_frame is not None else 0
  next_frame_id = float(current_frame_id)
  classify_scenes_next_frame_id = next_frame_id
  classify_events_next_frame_id = next_frame_id

  frames_batch: list[Frame] = list()

  for frame in container.decode(video_stream):
    if video_analysis_stop_event.is_set():
      break

    if (
      last_detected_frame is not None
      and round(frame.time, VideoDetectionsProvider.PERSISTED_FRACTION_DIGITS) <= last_detected_frame.timestamp
    ):
      continue

    if current_frame_id != int(next_frame_id):
      current_frame_id += 1
      continue

    image = frame.to_ndarray(format="rgb24")

    frame_id_increment = extract_video_frame_id_increment

    frames_batch.append(Frame(current_frame_id, frame.time, frame_id_increment, image, prep_size))

    current_frame_id += 1
    next_frame_id += frame_id_increment

    if len(frames_batch) == SCENE_CLASS_QUEUE_BATCH_SIZE:
      dispatch_to_scene_class_queue(SceneClassBatch(frames=frames_batch))
      update_metric_fps(decode_video_fps_cache, frames_batch)

      add_log_entry(f"{len(frames_batch)} frames decoded")

      frames_batch = []

  if frames_batch:
    dispatch_to_scene_class_queue(SceneClassBatch(frames=frames_batch))

  container.close()

  dispatch_to_scene_class_queue(None)
  add_log_entry("[blue]Extracting images finished[/blue]")

def create_video_state(video_file_name: str, video_stream: av.VideoStream):
  duration_seconds = float(video_stream.duration * video_stream.time_base)
  fps = float(video_stream.average_rate)
  total_frames = video_stream.frames if video_stream.frames > 0 else int(round(duration_seconds * fps))

  video_state = VideoState(
    filename=video_file_name,
    resolution=(video_stream.width, video_stream.height),
    duration_seconds=duration_seconds,
    current_seconds=0,
    total_frames=total_frames,
    current_frame=0,
    video_fps=fps,
    decode_video_fps=0,
    classify_scene_fps=0,
    classify_event_fps=0,
    detect_people_fps=0,
    track_people_fps=0,
    classify_people_fps=0,
    detect_jersey_num_fps=0,
    classify_jersey_num_fps=0,
    process_detections_fps=0,
  )

  return video_state

def dispatch_to_scene_class_queue(batch: SceneClassBatch):
  scene_class_queue.put(batch)
  update_queue_state(QueueNames.SceneClass)

def classify_scenes_worker(video_detections_file_path: Path):
  global classify_scenes_next_frame_id

  current_frame_group: SceneClassFrameGroup = None
  scene_class_frames_batch: list[SceneClassFrameGroup] = []
  event_class_frames_batch: list[Frame] = []
  previous_frame_group_scene_cut_cls: Frame | None = None
  overlap_class_results: dict = None

  while True:
    batch = scene_class_queue.get()
    update_queue_state(QueueNames.SceneClass)

    if batch is None:
      break

    for frame in batch.frames:
      if frame.id >= int(classify_scenes_next_frame_id):
        if current_frame_group is not None:
          scene_class_frames_batch.append(current_frame_group)
          
          if len(scene_class_frames_batch) == SCENE_CLASS_FRAMES_BATCH_SIZE:
            overlap_frame_groups, overlap_class_results, previous_frame_group_scene_cut_cls = process_scene_class_batch(
              scene_class_frames_batch,
              event_class_frames_batch,
              previous_frame_group_scene_cut_cls,
              overlap_class_results,
              video_detections_file_path,
            )
    
            scene_class_frames_batch = [*overlap_frame_groups]

        current_frame_group = SceneClassFrameGroup(frame, [])

        classify_scenes_next_frame_id += classify_scenes_frame_id_increment

      current_frame_group.frames.append(frame)

  if current_frame_group is not None:
    scene_class_frames_batch.append(current_frame_group)
  
  if scene_class_frames_batch:
    process_scene_class_batch(scene_class_frames_batch, event_class_frames_batch, previous_frame_group_scene_cut_cls, overlap_class_results, video_detections_file_path, is_last_batch=True)

  if event_class_frames_batch:
    dispatch_to_event_class_queue(EventClassBatch(frames=list(event_class_frames_batch)))

  dispatch_to_event_class_queue(None)
  add_log_entry("[blue]Classifying scenes finished[/blue]")

def process_scene_class_batch(
    scene_class_frames_batch: list[SceneClassFrameGroup],
    event_class_frames_batch: list[Frame],
    previous_frame_group_scene_cut_cls: SceneCutClass | None,
    overlap_class_results: dict,
    video_detections_file_path: Path,
    is_last_batch: bool = False,
  ):
  classified_frame_groups, overlap_frame_groups, overlap_class_results, previous_frame_group_scene_cut_cls = classify_scenes(
    scene_class_frames_batch,
    previous_frame_group_scene_cut_cls,
    overlap_class_results,
    is_last_batch
  )

  classified_frames = [
    frame
    for frame_group in classified_frame_groups
    for frame in frame_group.frames
  ]
  
  for classified_frame in classified_frames:
    event_class_frames_batch.append(classified_frame)

    if len(event_class_frames_batch) == EVENT_CLASS_QUEUE_BATCH_SIZE:
      dispatch_to_event_class_queue(EventClassBatch(frames=list(event_class_frames_batch)))
      update_metric_fps(classify_scene_fps_cache, event_class_frames_batch)

      event_class_frames_batch.clear()

  if SAVE_SCENE_IMAGES or SAVE_PERSON_IMAGES or SAVE_JERSEY_NUM_IMAGES:
    save_scene_images(scene_class_frames_batch, video_detections_file_path)

  add_log_entry(f"{len(scene_class_frames_batch)} scenes classified")

  return overlap_frame_groups, overlap_class_results, previous_frame_group_scene_cut_cls

def classify_scenes(
    batch: list[SceneClassFrameGroup],
    previous_frame_group_scene_cut_cls: SceneCutClass | None,
    overlap_class_results: dict,
    is_last_batch: bool,
  ):
  t_base = time.perf_counter()
  
  frame_count = len(batch)
  padding_count = SCENE_CLASS_FRAMES_BATCH_SIZE - frame_count
  
  sequence_starts: list[int] = []

  if frame_count <= SCENE_CLASS_SEQUENCE_LENGTH:
    sequence_starts = [0]
  else:
    sequence_starts = list(
      range(0, frame_count - SCENE_CLASS_SEQUENCE_LENGTH + 1, SCENE_CLASS_STRIDE)
    )

    # Ensure the final frame is covered.
    last_start = frame_count - SCENE_CLASS_SEQUENCE_LENGTH

    if sequence_starts[-1] != last_start:
      sequence_starts.append(last_start)

  images = preprocess_scene_class_images([g.frame.image for g in batch])

  if padding_count > 0:
    images = np.concatenate(
      [images, np.repeat(images[-1:], padding_count, axis=0)],
      axis=0,
    )

  frame_sequences = [
    batch[start : start + SCENE_CLASS_SEQUENCE_LENGTH]
    for start in sequence_starts
  ]

  image_sequences = np.stack(
    [
      images[start : start + SCENE_CLASS_SEQUENCE_LENGTH]
      for start in sequence_starts
    ],
    axis=0,
  )

  features = {
    SCENE_CLASS_INPUT_IMAGE: image_sequences
  }

  t_preprocess = time.perf_counter()

  class_results = scene_class_model.predict(features, batch_size=SCENE_CLASS_BATCH_SIZE, verbose=0)

  t_predict = time.perf_counter()

  classified_frame_groups, overlap_frame_groups, overlap_class_results, previous_frame_group_scene_cut_cls = evaluate_scene_class_results(
    class_results,
    batch,
    frame_sequences,
    previous_frame_group_scene_cut_cls,
    overlap_class_results,
    is_last_batch
  )

  t_evaluate = time.perf_counter()
  
  if SHOW_PERFORMANCE_METRICS:
    add_log_entry(f"classify_scenes - preprocess: {t_preprocess - t_base}")
    add_log_entry(f"classify_scenes - predict: {t_predict - t_preprocess}")
    add_log_entry(f"classify_scenes - evaluate: {t_evaluate - t_predict}")
    add_log_entry(f"classify_scenes - total: {t_evaluate - t_base}")

  return classified_frame_groups, overlap_frame_groups, overlap_class_results, previous_frame_group_scene_cut_cls

def evaluate_scene_class_results(
    class_results: dict[str, np.ndarray],
    batch: list[SceneClassFrameGroup],
    frame_sequences: list[list[SceneClassFrameGroup]],
    previous_frame_group_scene_cut_cls: SceneCutClass | None,
    overlap_class_results: dict,
    is_last_batch: bool,
  ):
  aggregated_class_results: dict[int, dict[str, list[np.ndarray]]] = overlap_class_results if overlap_class_results is not None else defaultdict(lambda: defaultdict(list))
  
  for sequence_index, sequence in enumerate(frame_sequences):
    for frame_index, frame_group in enumerate(sequence):
      frame_class_results = aggregated_class_results[frame_group.frame.id]

      if frame_index > 0:
        cut_result: np.ndarray = class_results[SCENE_CLASS_OUTPUT_CUT][sequence_index][frame_index - 1]
        frame_class_results[SCENE_CLASS_OUTPUT_CUT].append(cut_result)

      scene_result: np.ndarray = class_results[SCENE_CLASS_OUTPUT_SCENE][sequence_index][frame_index]  
      frame_class_results[SCENE_CLASS_OUTPUT_SCENE].append(scene_result)

  frames_count = len(batch)
  classified_frames_count = frames_count if is_last_batch else frames_count - SCENE_CLASS_OVERLAP

  classified_frame_groups = batch[:classified_frames_count]
  overlap_frame_groups = batch[classified_frames_count:]

  for frame_group in classified_frame_groups:
    scene_cut_cls, scene_cut_conf = evaluate_scene_cut(aggregated_class_results[frame_group.frame.id][SCENE_CLASS_OUTPUT_CUT], MIN_CLASS_RESULTS)
    scene_type_cls, scene_type_conf = evaluate_scene_type(aggregated_class_results[frame_group.frame.id][SCENE_CLASS_OUTPUT_SCENE], MIN_CLASS_RESULTS)

    frame_group.frame.is_new_scene = (
      (previous_frame_group_scene_cut_cls in TRANSITION_SCENE_CUT_CLASSES and scene_cut_cls == SceneCutClass.NONE) or
      (scene_cut_cls == SceneCutClass.HARD)
    )

    if scene_cut_cls is not None:
      previous_frame_group_scene_cut_cls = scene_cut_cls

    for frame in frame_group.frames:
      if scene_cut_cls is not None and scene_cut_conf is not None:
        frame.scene_cut = SceneCut(scene_cut_cls, scene_cut_conf)

      if (
        scene_type_cls is not None and scene_type_conf is not None and
        scene_cut_cls not in TRANSITION_SCENE_CUT_CLASSES
      ):
        frame.scene = Scene(scene_type_cls, scene_type_conf)

    del aggregated_class_results[frame_group.frame.id]

  return classified_frame_groups, overlap_frame_groups, aggregated_class_results, previous_frame_group_scene_cut_cls

def dispatch_to_event_class_queue(batch: EventClassBatch):
  event_class_queue.put(batch)
  update_queue_state(QueueNames.EventClass)

def classify_events_worker(video_detections_file_path: Path):
  global classify_events_next_frame_id
  
  current_frame_group: EventClassFrameGroup = None
  event_class_frames_batch: list[EventClassFrameGroup] = []
  person_detection_frames_batch: list[Frame] = []
  carry_over_nms_frame_groups: list[EventClassFrameGroup] = None
  overlap_class_results: dict = None

  while True:
    batch = event_class_queue.get()
    update_queue_state(QueueNames.EventClass)

    if batch is None:
      break

    for frame in batch.frames:
      if frame.id >= int(classify_events_next_frame_id):
        if current_frame_group is not None:
          event_class_frames_batch.append(current_frame_group)
          
          if len(event_class_frames_batch) == EVENT_CLASS_FRAMES_BATCH_SIZE:
            overlap_frame_groups, carry_over_nms_frame_groups, overlap_class_results = process_event_class_batch(
              event_class_frames_batch,
              carry_over_nms_frame_groups,
              person_detection_frames_batch,
              overlap_class_results,
              video_detections_file_path,
            )
    
            event_class_frames_batch = [*overlap_frame_groups]

        current_frame_group = EventClassFrameGroup(frame, [])

        classify_events_next_frame_id += classify_events_frame_id_increment

      current_frame_group.frames.append(frame)

  if current_frame_group is not None:
    event_class_frames_batch.append(current_frame_group)
  
  if event_class_frames_batch:
    process_event_class_batch(event_class_frames_batch, carry_over_nms_frame_groups, person_detection_frames_batch, overlap_class_results, video_detections_file_path, is_last_batch=True)

  if person_detection_frames_batch:
    dispatch_to_person_detection_queue(PersonDetectionBatch(frames=list(person_detection_frames_batch)))

  dispatch_to_person_detection_queue(None)
  add_log_entry("[blue]Classifying events finished[/blue]")

def process_event_class_batch(
    event_class_frames_batch: list[EventClassFrameGroup],
    carry_over_nms_frame_groups: list[EventClassFrameGroup] | None,
    person_detection_frames_batch: list[Frame],
    overlap_class_results: dict | None,
    video_detections_file_path: Path,
    is_last_batch: bool = False,
  ):
  classified_frame_groups, carry_over_nms_frame_groups, overlap_frame_groups, overlap_class_results = classify_events(
    event_class_frames_batch,
    carry_over_nms_frame_groups,
    overlap_class_results,
    is_last_batch
  )

  classified_frames = [
    frame
    for frame_group in classified_frame_groups
    for frame in frame_group.frames
  ]
  
  for classified_frame in classified_frames:
    person_detection_frames_batch.append(classified_frame)

    if len(person_detection_frames_batch) == PERSON_DETECTION_BATCH_SIZE:
      dispatch_to_person_detection_queue(PersonDetectionBatch(frames=list(person_detection_frames_batch)))
      update_metric_fps(classify_event_fps_cache, person_detection_frames_batch)

      person_detection_frames_batch.clear()

  if SAVE_EVENT_IMAGES:
    raise NotImplementedError()
    # save_event_images(event_class_frames_batch, video_detections_file_path)

  add_log_entry(f"{len(event_class_frames_batch)} events classified")

  return overlap_frame_groups, carry_over_nms_frame_groups, overlap_class_results

def classify_events(
    batch: list[EventClassFrameGroup],
    carry_over_nms_frame_groups: list[EventClassFrameGroup] | None,
    overlap_class_results: dict | None,
    is_last_batch: bool,
  ):
  t_base = time.perf_counter()
  
  frame_count = len(batch)
  padding_count = EVENT_CLASS_FRAMES_BATCH_SIZE - frame_count
  
  sequence_starts: list[int] = []

  if frame_count <= EVENT_CLASS_SEQUENCE_LENGTH:
    sequence_starts = [0]
  else:
    sequence_starts = list(
      range(0, frame_count - EVENT_CLASS_SEQUENCE_LENGTH + 1, EVENT_CLASS_STRIDE)
    )

    # Ensure the final frame is covered.
    last_start = frame_count - EVENT_CLASS_SEQUENCE_LENGTH

    if sequence_starts[-1] != last_start:
      sequence_starts.append(last_start)

  images = preprocess_event_class_images([g.frame.image for g in batch])

  if padding_count > 0:
    images = np.concatenate(
      [images, np.repeat(images[-1:], padding_count, axis=0)],
      axis=0,
    )

  frame_sequences = [
    batch[start : start + EVENT_CLASS_SEQUENCE_LENGTH]
    for start in sequence_starts
  ]

  image_sequences = np.stack(
    [
      images[start : start + EVENT_CLASS_SEQUENCE_LENGTH]
      for start in sequence_starts
    ],
    axis=0,
  )

  features = {
    EVENT_CLASS_INPUT_IMAGE: image_sequences
  }

  t_preprocess = time.perf_counter()

  class_results = event_class_model.predict(features, batch_size=EVENT_CLASS_BATCH_SIZE, verbose=0)

  t_predict = time.perf_counter()

  classified_frame_groups, carry_over_nms_frame_groups, overlap_frame_groups, overlap_class_results = evaluate_event_class_results(
    class_results,
    batch,
    frame_sequences,
    carry_over_nms_frame_groups,
    overlap_class_results,
    is_last_batch
  )

  t_evaluate = time.perf_counter()
  
  if SHOW_PERFORMANCE_METRICS:
    add_log_entry(f"classify_events - preprocess: {t_preprocess - t_base}")
    add_log_entry(f"classify_events - predict: {t_predict - t_preprocess}")
    add_log_entry(f"classify_events - evaluate: {t_evaluate - t_predict}")
    add_log_entry(f"classify_events - total: {t_evaluate - t_base}")

  return classified_frame_groups, carry_over_nms_frame_groups, overlap_frame_groups, overlap_class_results

def evaluate_event_class_results(
    class_results: dict[str, np.ndarray],
    batch: list[EventClassFrameGroup],
    frame_sequences: list[list[EventClassFrameGroup]],
    carry_over_nms_frame_groups: list[EventClassFrameGroup] | None,
    overlap_class_results: dict | None,
    is_last_batch: bool,
  ):
  aggregated_class_results: dict[int, dict[str, list[np.ndarray]]] = overlap_class_results if overlap_class_results is not None else defaultdict(lambda: defaultdict(list))
  
  for sequence_index, sequence in enumerate(frame_sequences):
    sequence_length = len(sequence)
    effective_window_end = min(EVENT_CLASS_SEQUENCE_LENGTH - EVENT_CLASS_MARGINS, sequence_length)
    effective_window = sequence[EVENT_CLASS_MARGINS:effective_window_end]

    for frame_index, frame_group in enumerate(effective_window):
      frame_class_results = aggregated_class_results[frame_group.frame.id]

      replay_result: np.ndarray = class_results[EVENT_CLASS_OUTPUT_REPLAY][sequence_index][frame_index + EVENT_CLASS_MARGINS]
      frame_class_results[EVENT_CLASS_OUTPUT_REPLAY].append(replay_result)

      scoring_result: np.ndarray = class_results[EVENT_CLASS_OUTPUT_SCORING][sequence_index][frame_index + EVENT_CLASS_MARGINS]
      frame_class_results[EVENT_CLASS_OUTPUT_SCORING].append(scoring_result)

  frames_count = len(batch)
  classified_frames_count = frames_count if is_last_batch else frames_count - EVENT_CLASS_OVERLAP

  classified_frame_groups = batch[:classified_frames_count]
  all_classified_frame_groups = carry_over_nms_frame_groups + classified_frame_groups if carry_over_nms_frame_groups is not None else classified_frame_groups
  overlap_frame_groups = batch[classified_frames_count:]

  replay_results: dict[int, tuple[bool | None, float | None]] = {
    group.frame.id: (group.frame.replay.cls, group.frame.replay.conf) if group.frame.replay is not None else (None, None)
    for group in carry_over_nms_frame_groups
  } if carry_over_nms_frame_groups is not None else {}
  scoring_results: dict[int, tuple[bool | None, float | None]] = {
    group.frame.id: (group.frame.scoring.cls, group.frame.scoring.conf) if group.frame.scoring is not None else (None, None)
    for group in carry_over_nms_frame_groups
  } if carry_over_nms_frame_groups is not None else {}

  for frame_group in classified_frame_groups:
    replay_results[frame_group.frame.id] = evaluate_event_replay(aggregated_class_results[frame_group.frame.id][EVENT_CLASS_OUTPUT_REPLAY])
    scoring_results[frame_group.frame.id] = evaluate_event_scoring(aggregated_class_results[frame_group.frame.id][EVENT_CLASS_OUTPUT_SCORING])

  apply_temporal_nms(scoring_results, EVENT_CLASS_SCORING_NMS_RADIUS)

  for frame_group in all_classified_frame_groups:
    for frame in frame_group.frames:
      event_replay_cls, event_replay_conf = replay_results[frame_group.frame.id]
      event_scoring_cls, event_scoring_conf = scoring_results[frame_group.frame.id]

      if event_replay_cls is not None and event_replay_conf is not None:
        frame.replay = Replay(event_replay_cls, event_replay_conf)

      if event_scoring_cls is not None and event_scoring_conf is not None:
        frame.scoring = EventScoring(event_scoring_cls, event_scoring_conf)

    if frame_group in classified_frame_groups:
      del aggregated_class_results[frame_group.frame.id]

  final_classified_frame_groups = all_classified_frame_groups if is_last_batch else all_classified_frame_groups[:-EVENT_CLASS_SCORING_NMS_RADIUS]
  carry_over_nms_frame_groups = None if is_last_batch else all_classified_frame_groups[-EVENT_CLASS_SCORING_NMS_RADIUS:]

  return final_classified_frame_groups, carry_over_nms_frame_groups, overlap_frame_groups, aggregated_class_results

def apply_temporal_nms(results: dict[int, tuple[bool | None, float | None]], nms_radius: int):
  candidates = sorted(
    (
      (frame_index, conf)
      for frame_index, (cls, conf) in enumerate(results.values())
      if cls is True and conf is not None
    ),
    key=lambda x: x[1],
    reverse=True,
  )

  selected: set[int] = []

  for frame_index, conf in candidates:
    if all(
      abs(frame_index - selected_frame_index) > nms_radius
      for selected_frame_index in selected
    ):
      selected.append(frame_index)

  for frame_index, (frame_id, (_, conf)) in enumerate(results.items()):
    if frame_index not in selected:
      results[frame_id] = (False, conf)

def dispatch_to_person_detection_queue(batch: PersonDetectionBatch):
  person_detection_queue.put(batch)
  update_queue_state(QueueNames.PersonDetection)

def detect_people_worker():
  track_people_batch: list[FrameDetection] = []

  while True:
    batch = person_detection_queue.get()
    update_queue_state(QueueNames.PersonDetection)

    if batch is None:
      break

    wide_scene_frames = [f for f in batch.frames if f.scene is not None and f.scene.cls == SceneClass.WIDE]
    not_wide_scene_frames = [f for f in batch.frames if f not in wide_scene_frames]

    if not_wide_scene_frames:
      dispatch_to_process_detections_queue(ProcessDetectionsBatch(frames=not_wide_scene_frames))

    if not wide_scene_frames:
      continue

    detections = detect_people(wide_scene_frames)

    for detection in detections:
      if len(track_people_batch) == PERSON_TRACK_BATCH_SIZE:
        dispatch_to_person_track_queue(track_people_batch)
        update_metric_fps(detect_people_fps_cache, frames=[d.frame for d in track_people_batch])
        track_people_batch = []

      track_people_batch.append(detection)

  if track_people_batch:
    dispatch_to_person_track_queue(track_people_batch)
    update_metric_fps(detect_people_fps_cache, frames=[d.frame for d in track_people_batch])

  dispatch_to_person_track_queue(None)

  add_log_entry("[blue]Detecting people finished[/blue]")

def dispatch_to_person_track_queue(batch: list[FrameDetection]):
  person_track_queue.put(batch)
  update_queue_state(QueueNames.PersonTrack)

def track_people_worker():
  while True:
    frame_detections = person_track_queue.get()
    update_queue_state(QueueNames.PersonTrack)

    if frame_detections is None:
      break

    person_detections = track_people(frame_detections)

    detection_frames = [f.frame for f in frame_detections if any(d.frame_id == f.frame.id for d in person_detections)]
    no_detection_frames = [f.frame for f in frame_detections if f.frame not in detection_frames]

    if no_detection_frames:
      dispatch_to_process_detections_queue(ProcessDetectionsBatch(frames=no_detection_frames))

    if not detection_frames:
      continue

    dispatch_to_person_class_queue(PersonDetectionBatch(frames=detection_frames, person_detections=person_detections))
    update_metric_fps(track_people_fps_cache, [f.frame for f in frame_detections])

  dispatch_to_person_class_queue(None)
  add_log_entry("[blue]Tracking people finished[/blue]")

def dispatch_to_person_class_queue(batch: PersonDetectionBatch):
  person_class_queue.put(batch)
  update_queue_state(QueueNames.PersonClass)

def classify_people_worker(match_info: MatchInfo, video_detections_file_path: Path):
  while True:
    batch = person_class_queue.get()
    update_queue_state(QueueNames.PersonClass)

    if batch is None:
      break

    person_detections: dict[int, list[PersonDetection]] = defaultdict(list)
    
    for detection in batch.person_detections:
      person_detections[detection.id].append(detection)

    best_person_detections = get_best_person_detections(person_detections)

    classify_people(best_person_detections, person_detections, match_info, video_detections_file_path)

    dispatch_to_jersey_num_detection_queue(batch.to_jersey_num_detection_batch(person_detections, best_person_detections))
    update_metric_fps(classify_people_fps_cache, batch.frames)

  dispatch_to_jersey_num_detection_queue(None)
  add_log_entry("[blue]Classifying people finished[/blue]")

def dispatch_to_jersey_num_detection_queue(batch: JerseyNumDetectionBatch):
  jersey_num_region_detection_queue.put(batch)
  update_queue_state(QueueNames.JereseyNumRegionDetection)

def detect_jersey_num_region_worker():
  while True:
    batch = jersey_num_region_detection_queue.get()
    update_queue_state(QueueNames.JereseyNumRegionDetection)

    if batch is None:
      break

    player_with_jersey_num_detections = detect_jersey_num_region(batch.best_person_detections, batch.frames)

    dispatch_to_jersey_num_class_queue(batch.to_jersey_num_class_batch(player_with_jersey_num_detections))
    update_metric_fps(detect_jersey_num_region_fps_cache, batch.frames)

  dispatch_to_jersey_num_class_queue(None)
  add_log_entry("[blue]Detecting jersey numbers finished[/blue]")

def dispatch_to_jersey_num_class_queue(batch: JerseyNumClassBatch):
  jersey_num_class_queue.put(batch)
  update_queue_state(QueueNames.JereseyNumClass)

def classify_jersey_num_worker(video_detections_file_path: Path):
  while True:
    batch = jersey_num_class_queue.get()
    update_queue_state(QueueNames.JereseyNumClass)

    if batch is None:
      break

    classify_jersey_num(batch.player_with_jersey_num_detections, batch.person_detections, video_detections_file_path)

    dispatch_to_process_detections_queue(batch.to_process_detections_batch())
    update_metric_fps(classify_jersey_num_fps_cache, batch.frames)

  dispatch_to_process_detections_queue(None)
  add_log_entry("[blue]Classifying jersey numbers finished[/blue]")

def dispatch_to_process_detections_queue(batch: ProcessDetectionsBatch):
  process_detections_queue.put(batch)
  update_queue_state(QueueNames.ProcessDetections)

def process_detections_worker(video_detections_file_path: Path):
  last_detected_frame = analysis_video_detections_provider.get_last_detected_frame()
  next_frame_id = float(last_detected_frame.id) + 1 if last_detected_frame is not None else float(0)
  unprocessed_frames: list[Frame] = []

  while True:
    batch = process_detections_queue.get()
    update_queue_state(QueueNames.ProcessDetections)

    if batch is None:
      break

    if SAVE_DETECTED_PERSON_INFO and batch.best_person_detections:
      save_detected_person_info(batch.best_person_detections, batch.frames, video_detections_file_path)

    if batch.person_detections:
      detections = [
        detection
        for frame_detections in batch.person_detections.values()
        for detection in frame_detections
      ]

      update_frames(batch.frames, detections)

    frame_infos, next_frame_id = create_frame_infos(batch.frames, unprocessed_frames, next_frame_id)

    persist_frame_infos(frame_infos=frame_infos)

  persist_frame_infos(
    frame_infos=[f.to_frame_info() for f in unprocessed_frames],
  )

  video_analysis_finished_event.set()

  add_log_entry("[blue]Processing detections finished[/blue]")

def adjust_analysis_parameters_worker():
  global extract_video_frame_id_increment

  while True:
    if video_analysis_finished_event.is_set() or video_analysis_stop_event.is_set():
      break

    video_state = dashboard_state.video
    params_state = dashboard_state.params

    if not video_state or not params_state:
      time.sleep(1)
      continue

    start = time.perf_counter()
    elapsed = 0.0
    process_detections_fps: list[int] = []

    while elapsed < METRIC_CACHE_TTL:
      time.sleep(1)

      process_detections_fps.append(video_state.process_detections_fps)

      elapsed = time.perf_counter() - start

    average_process_detections_fps = sum(process_detections_fps) / len(process_detections_fps)

    if average_process_detections_fps < video_state.video_fps * MIN_TARGET_RATIO and extract_video_frame_id_increment < MAX_FRAME_ID_INCREMENT:
      extract_video_frame_id_increment += FRAME_ID_INCREMENT_CHANGE
    elif average_process_detections_fps > video_state.video_fps * MAX_TARGET_RATIO and extract_video_frame_id_increment > MIN_FRAME_ID_INCREMENT:
      extract_video_frame_id_increment -= FRAME_ID_INCREMENT_CHANGE

    params_state.frame_id_increment = extract_video_frame_id_increment

def video_analysis_cleanup_worker():
  global is_processing_video

  for thread in analyse_video_threads:
    thread.join()

  unload_models()

  video_analysis_finished_event.clear()
  video_analysis_stop_event.clear()
  is_processing_video = False
  video_analysis_stopped_event.set()

def create_frame_infos(frames: list[Frame], unprocessed_frames: list[Frame], next_frame_id: float):
  frame_infos: list[FrameInfo] = []
  
  while unprocessed_frames and unprocessed_frames[0].id == int(next_frame_id):
    frame = unprocessed_frames[0]

    unprocessed_frames.remove(frame)
    frame_infos.append(frame.to_frame_info())
    
    next_frame_id += frame.frame_id_increment

  for frame in frames:
    if frame.id > int(next_frame_id):
      if not unprocessed_frames or unprocessed_frames[-1].id < frame.id:
        unprocessed_frames.append(frame)
      elif unprocessed_frames[0].id > frame.id:
        unprocessed_frames.insert(0, frame)
      else:
        index = None

        for i, unprocessed_frame in enumerate(unprocessed_frames):
          if unprocessed_frame.id > frame.id:
            index = i
            break

        if index is None:
          raise Exception(f"Invalid frame ID: {frame.id}")

        unprocessed_frames.insert(index, frame)

      continue

    if frame.id < int(next_frame_id):
      raise Exception(f"Invalid frame ID: {frame.id}")

    frame_infos.append(frame.to_frame_info())

    next_frame_id += frame.frame_id_increment

  return frame_infos, next_frame_id

def persist_frame_infos(frame_infos: list[FrameInfo]):
  analysis_video_detections_provider.persist_frames(frame_infos)

  update_video_detected_frames(frame_infos)
  update_metric_fps(process_detections_fps_cache, frame_infos)

def dashboard_worker():
  dashboard = create_dashboard()

  with Live(dashboard, refresh_per_second=DASHBOARD_REFRESH_PER_SECOND):
    while not shutdown_event.is_set():
      if dashboard_state.video is not None:
        calculate_all_metrics_fps()

        video_state = dashboard_state.video

        dashboard["video"].update(
          create_video_panel(
            filename=video_state.filename,
            resolution=video_state.resolution,
            duration_seconds=video_state.duration_seconds,
            current_seconds=video_state.current_seconds,
            frame=video_state.current_frame,
            total_frames=video_state.total_frames,
            video_fps=video_state.video_fps,
            decode_video_fps=video_state.decode_video_fps,
            classify_scene_fps=video_state.classify_scene_fps,
            classify_event_fps=video_state.classify_event_fps,
            detect_people_fps=video_state.detect_people_fps,
            classify_people_fps=video_state.classify_people_fps,
            detect_jersey_num_reg_fps=video_state.detect_jersey_num_fps,
            track_people_fps=video_state.track_people_fps,
            classify_jersey_num_fps=video_state.classify_jersey_num_fps,
            process_detections_fps=video_state.process_detections_fps,
          )
        )

      if dashboard_state.params is not None:
        dashboard["params"].update(
          create_params_panel(frame_id_increment=dashboard_state.params.frame_id_increment)
        )

      dashboard["queues"].update(
        create_queues_panel(queues=dashboard_state.queues)
      )
      
      dashboard["logs"].update(
        create_logs_panel(logs=dashboard_state.logs, max_lines=MAX_LOG_ENTRY_COUNT)
      )
      
      time.sleep(0.1)

def detect_people(frames: list[Frame]):
  t_base = time.perf_counter()

  det_arrays = person_detection_model.detect(
    [f.image for f in frames],
    conf=PERSON_DETECTION_MIN_CONFIDENCE,
    classes=[YOLO_Class.PERSON],
    max_det=PERSON_DETECTION_MAX_DETECTIONS,
  )

  detections = [
    FrameDetection(frame, Boxes(det_array, frame.image.shape[:2]))
    for frame, det_array in zip(frames, det_arrays)
  ]

  t_total = time.perf_counter() - t_base

  if SHOW_PERFORMANCE_METRICS:
    timings = person_detection_model.last_timings

    add_log_entry(f"detect_people - preprocess: {timings.get('preprocess', 0.0)}")
    add_log_entry(f"detect_people - infer: {timings.get('infer', 0.0)}")
    add_log_entry(f"detect_people - postprocess: {timings.get('postprocess', 0.0)}")
    add_log_entry(f"detect_people - total: {t_total}")

  add_log_entry(f"{len(detections)} people detected")

  return detections

def track_people(frame_detections: list[FrameDetection]):
  global next_person_id

  detections: list[PersonDetection] = []

  resets = [
    bool(frame_detection.frame.is_new_scene)
    for frame_detection in frame_detections
  ]

  frames_tracks = person_tracker.track(
    images=[fd.frame.image for fd in frame_detections],
    results=[fd.boxes for fd in frame_detections],
    resets=resets,
  )

  for frame_detection, tracks, reset in zip(frame_detections, frames_tracks, resets):
    if reset:
      person_ids_by_track_id.clear()

    for track in tracks:
      track_id = int(track[4])
      if track_id not in person_ids_by_track_id:
        person_ids_by_track_id[track_id] = next_person_id
        next_person_id += 1
      person_id = person_ids_by_track_id[track_id]
      index = int(track[7])
      bbox = frame_detection.boxes[index].xyxy[0].astype(int).tolist()
      conf = frame_detection.boxes[index].conf[0].astype(float)

      x1, y1, x2, y2 = bbox
      person_image = frame_detection.frame.image[y1:y2, x1:x2]
      detections.append(PersonDetection(person_id, frame_detection.frame.id, bbox, conf, person_image))

  return detections

def classify_people(
    best_person_detections: list[PersonDetection],
    person_detections: dict[int, list[PersonDetection]],
    match_info: MatchInfo,
    video_detections_file_path: Path,
  ):
  t_base = time.perf_counter()

  images = preprocess_person_class_images([d.image for d in best_person_detections])

  t_preprocess = time.perf_counter()

  features = {
    PERSON_CLASS_INPUT_IMAGE: images,  # noqa: F821
    PERSON_CLASS_INPUT_HOME: np.full((len(images),), match_info.home.cls, dtype="int32"),
    PERSON_CLASS_INPUT_AWAY: np.full((len(images),), match_info.away.cls, dtype="int32"),
  }

  class_results = person_class_model.predict(features, batch_size=PERSON_CLASS_BATCH_SIZE, verbose=0)

  t_predict = time.perf_counter()

  evaluate_person_class_results(class_results, person_detections, match_info)

  t_evaluate = time.perf_counter()

  if SAVE_PERSON_IMAGES or SAVE_JERSEY_NUM_IMAGES:
    frame_detections: dict[int, list[PersonDetection]] = defaultdict(list)
    
    for detections in person_detections.values():
      for detection in detections:
        if ((not SAVE_PERSON_IMAGES and detection.type_cls != PersonClass.PLAYER) or
            detection.frame_id % SAVED_IMAGES != 0
        ):
          continue

        frame_detections[detection.frame_id].append(detection)

    save_person_images(frame_detections, best_person_detections, video_detections_file_path, match_info)

  if SHOW_PERFORMANCE_METRICS:
    add_log_entry(f"classify_people - preprocess: {t_preprocess - t_base}")
    add_log_entry(f"classify_people - predict: {t_predict - t_preprocess}")
    add_log_entry(f"classify_people - evaluate: {t_evaluate - t_predict}")
    add_log_entry(f"classify_people - total: {t_evaluate - t_base}")

  add_log_entry(f"{len(best_person_detections)} people classified")

def evaluate_person_class_results(
    class_results: dict[str, np.ndarray],
    person_detections: dict[int, list[PersonDetection]],
    match_info: MatchInfo,
  ):
  global class_results_cache

  for i, (person_id, detections) in enumerate(person_detections.items()):
    # Update cached results
    cached_results: dict[str, list[np.ndarray]] = class_results_cache.get(person_id, defaultdict(list))

    current_type_result: np.ndarray = class_results[PERSON_CLASS_OUTPUT_TYPE][i]
    current_side_result: np.ndarray = class_results[PERSON_CLASS_OUTPUT_SIDE][i]

    cached_results[PERSON_CLASS_OUTPUT_TYPE].append(current_type_result)
    cached_results[PERSON_CLASS_OUTPUT_SIDE].append(current_side_result)

    class_results_cache[person_id] = cached_results

    # Evaluate person info
    player_team_info = player_side_conf = player_jersey_num_visible = player_jersey_num_visible_conf = None

    type_cls, type_conf = evaluate_person_type(cached_results[PERSON_CLASS_OUTPUT_TYPE], MIN_CLASS_RESULTS)

    if type_cls is PersonClass.PLAYER:
      jersey_num_visible_result: np.ndarray = class_results[PERSON_CLASS_OUTPUT_JERSEY_NUM_VISIBLE][i]

      side_cls, player_side_conf = evaluate_player_side(cached_results[PERSON_CLASS_OUTPUT_SIDE], MIN_CLASS_RESULTS)
      player_jersey_num_visible, player_jersey_num_visible_conf = evaluate_jersey_num_visible(jersey_num_visible_result)

      if side_cls is not None:
        player_team_info = match_info.home if side_cls is SideClass.HOME else match_info.away

    # Update detections
    for detection in detections:
      detection.type_cls = type_cls
      detection.type_conf = type_conf
      detection.player_team_info = player_team_info
      detection.player_team_conf = player_side_conf
      detection.player_jersey_num = (
        JerseyNumDetection(player_jersey_num_visible, player_jersey_num_visible_conf)
        if player_jersey_num_visible is not None and player_jersey_num_visible_conf is not None
        else None
      )

def detect_jersey_num_region(best_person_detections: list[PersonDetection], frames: list[Frame]):
  t_base = time.perf_counter()

  player_with_visible_jersey_num_detections = [d for d in best_person_detections if d.type_cls is PersonClass.PLAYER and d.player_jersey_num.visible]
  player_with_jersey_num_detections: list[PersonDetection] = []

  if not player_with_visible_jersey_num_detections:
    return player_with_jersey_num_detections

  t_prepare = time.perf_counter()

  for batch_detections in batched(player_with_visible_jersey_num_detections, JERSEY_NUM_REGION_DETECTION_BATCH_SIZE):
    t_batch_base = time.perf_counter()

    det_arrays = jersey_num_region_detection_model.detect(
      [d.image for d in batch_detections],
      conf=JERSEY_NUM_REGION_DETECTION_MIN_CONFIDENCE,
      max_det=2,
    )

    t_batch_predict = time.perf_counter()

    for detection, det_array in zip(batch_detections, det_arrays):
      regions: list[JerseyNumRegionDetection] = []

      for row in det_array:
        bbox = row[:4].astype(int).tolist()
        conf = float(row[4])

        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        if w < JERSEY_NUM_REGION_DETECTION_MIN_WIDTH or h < JERSEY_NUM_REGION_DETECTION_MIN_HEIGHT:
          continue

        image = detection.image[y1:y2, x1:x2]

        regions.append(JerseyNumRegionDetection(bbox, conf, image))

      detection.player_jersey_num.regions = regions

      if regions:
        player_with_jersey_num_detections.append(detection)

    t_batch_evaluate = time.perf_counter()

    if SHOW_PERFORMANCE_METRICS:
      timings = jersey_num_region_detection_model.last_timings

      add_log_entry(f"detect_jersey_num - batch preprocess: {timings.get('preprocess', 0.0)}")
      add_log_entry(f"detect_jersey_num - batch infer: {timings.get('infer', 0.0)}")
      add_log_entry(f"detect_jersey_num - batch postprocess: {timings.get('postprocess', 0.0)}")
      add_log_entry(f"detect_jersey_num - batch evaluate: {t_batch_evaluate - t_batch_predict}")
      add_log_entry(f"detect_jersey_num - batch total: {t_batch_evaluate - t_batch_base}")

  t_total = time.perf_counter()

  if SHOW_PERFORMANCE_METRICS:
    add_log_entry(f"detect_jersey_num - prepare: {t_prepare - t_base}")
    add_log_entry(f"detect_jersey_num - predict total: {t_total - t_prepare}")
    add_log_entry(f"detect_jersey_num - total: {t_total - t_base}")

  add_log_entry(f"{len(player_with_jersey_num_detections)}/{len(player_with_visible_jersey_num_detections)} jersey number regions detected ({len(frames)})")

  return player_with_jersey_num_detections

def classify_jersey_num(
    player_with_jersey_num_detections: list[PersonDetection],
    person_detections: dict[int, list[PersonDetection]],
    video_detections_file_path: Path,
  ):
  if not player_with_jersey_num_detections:
    return

  player_with_single_jersey_num_detections = [d for d in player_with_jersey_num_detections if len(d.player_jersey_num.regions) == 1]

  if player_with_single_jersey_num_detections:
    t_base = time.perf_counter()

    jersey_num_images = [d.player_jersey_num.regions[0].image for d in player_with_single_jersey_num_detections]
    
    features = {
      JERSEY_NUM_CLASS_INPUT_IMAGE: preprocess_jersey_num_class_images(jersey_num_images),
    }

    t_preprocess = time.perf_counter()

    class_results = jersey_num_class_model.predict(features, batch_size=JERSEY_NUM_CLASS_BATCH_SIZE, verbose=0)

    t_predict = time.perf_counter()

    update_class_results_cache_with_player_jersey_num_class_results(class_results, player_with_single_jersey_num_detections)

    if SHOW_PERFORMANCE_METRICS:
      add_log_entry(f"classify_jersey_num - preprocess: {t_preprocess - t_base}")
      add_log_entry(f"classify_jersey_num - predict: {t_predict - t_preprocess}")
      add_log_entry(f"classify_jersey_num - total: {t_predict - t_base}")

  evaluate_player_jersey_num(person_detections)

  if SAVE_JERSEY_NUM_IMAGES:
    save_jersey_num_images(player_with_jersey_num_detections, video_detections_file_path)

  add_log_entry(f"{len(player_with_single_jersey_num_detections)} jersey number classified")

def update_class_results_cache_with_player_jersey_num_class_results(
    class_results: dict[str, np.ndarray],
    detections: list[PersonDetection],
  ):
  global class_results_cache

  for i, detection in enumerate(detections):
    person_id = detection.id

    cached_results: dict[str, list[np.ndarray]] = class_results_cache[person_id]

    current_jersey_num_digit_10_result: np.ndarray = class_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_10][i]
    current_jersey_num_digit_1_result: np.ndarray = class_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_1][i]
    current_jersey_num_digit_length_result: np.ndarray = class_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH][i]
    current_jersey_num_conf_result: np.ndarray = class_results[JERSEY_NUM_CLASS_OUTPUT_CONF][i]

    current_jersey_num, current_jersey_num_conf = evaluate_jersey_num(
      digit_10_results=[current_jersey_num_digit_10_result],
      digit_1_results=[current_jersey_num_digit_1_result],
      digit_length_results=[current_jersey_num_digit_length_result],
      conf_results=[current_jersey_num_conf_result],
    )

    if current_jersey_num is not None:
      cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_10].append(current_jersey_num_digit_10_result)
      cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_1].append(current_jersey_num_digit_1_result)
      cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH].append(current_jersey_num_digit_length_result)
      cached_results[JERSEY_NUM_CLASS_OUTPUT_CONF].append(current_jersey_num_conf_result)

      detection.player_jersey_num.regions[0].num = current_jersey_num
      detection.player_jersey_num.regions[0].num_conf = current_jersey_num_conf

    class_results_cache[person_id] = cached_results

def evaluate_player_jersey_num(person_detections: dict[int, list[PersonDetection]]):
  for person_id, detections in person_detections.items():
    first_detection = detections[0]

    if first_detection.type_cls != PersonClass.PLAYER or first_detection.player_team_info is None:
      continue

    cached_results: dict[str, list[np.ndarray]] = class_results_cache[person_id]

    team_squad = first_detection.player_team_info.squad

    jersey_num, jersey_num_conf = evaluate_jersey_num(
      digit_10_results=cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_10],
      digit_1_results=cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_1],
      digit_length_results=cached_results[JERSEY_NUM_CLASS_OUTPUT_DIGIT_LENGTH],
      conf_results=cached_results[JERSEY_NUM_CLASS_OUTPUT_CONF],
      team_jersey_nums=team_squad.keys(),
    )

    for detection in detections:
      detection.player_jersey_num.num = jersey_num
      detection.player_jersey_num.num_conf = jersey_num_conf

def save_scene_images(
    batch: list[SceneClassFrameGroup],
    video_detections_file_path: Path,
  ):
  frames = [
    frame
    for group in batch
    for frame in group.frames
    if frame.id % SAVED_IMAGES == 0
  ]

  match_detected_images_folder = SAVE_IMAGES_FOLDER / video_detections_file_path.stem
  match_detected_images_folder.mkdir(parents=True, exist_ok=True)

  for frame in frames:
    if (not SAVE_SCENE_IMAGES and
        (frame.scene is None or frame.scene.cls != SceneClass.WIDE)
    ):
      continue

    scene_image_name = (
      f"scene_{frame.id}_{frame.scene.cls.name}_{frame.scene.conf:.1f}.jpg"
      if frame.scene is not None
      else f"scene_{frame.id}.jpg"
    )
    scene_image_destination_path = match_detected_images_folder / scene_image_name

    cv2.imwrite(scene_image_destination_path, cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR))

def save_person_images(
    frame_detections: dict[int, list[PersonDetection]],
    best_person_detections: list[PersonDetection],
    video_detections_file_path: Path,
    match_info: MatchInfo,
  ):
  match_detected_images_folder = SAVE_IMAGES_FOLDER / video_detections_file_path.stem
  match_detected_images_folder.mkdir(parents=True, exist_ok=True)

  for frame_id, frame_person_detections in frame_detections.items():
    scene_image_paths = list(match_detected_images_folder.glob(f"scene_{frame_id}_*.jpg"))

    if len(scene_image_paths) == 0:
      raise Exception(f"Scene image 'scene_{frame_id}*' does not exist")
    
    if len(scene_image_paths) > 1:
      raise Exception(f"More than on scene image 'scene_{frame_id}*' exists")

    scene_image_path = scene_image_paths[0]
    scene_image = cv2.imread(str(scene_image_path))

    for detection in frame_person_detections:
      # Draw person bbox on scene image
      x1, y1, x2, y2 = detection.bbox

      rect_color = PERSON_OTHER_COLOR

      if detection.type_cls is PersonClass.PLAYER:
        rect_color = PERSON_PLAYER_HOME_COLOR if detection.player_team_info is not None and detection.player_team_info.cls == match_info.home.cls else PERSON_PLAYER_AWAY_COLOR
      elif detection.type_cls is PersonClass.REFEREE:
        rect_color = PERSON_REFEREE_COLOR
      
      cv2.rectangle(scene_image, (x1, y1), (x2, y2), rect_color, 1 )
      cv2.putText(scene_image, f"{detection.id} - {detection.bbox_conf:.1f}", (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.imwrite(scene_image_path, scene_image)

  for detection in best_person_detections:
    person_detected_images_folder = match_detected_images_folder / "person" / str(detection.id)
    person_detected_images_folder.mkdir(parents=True, exist_ok=True)

    # Save person image
    person_name = PersonClass(detection.type_cls).name.lower() if detection.type_cls is not None else "person"
    team_info = f"_{detection.player_team_info.cls}_{detection.player_team_conf:.1f}" if detection.player_team_info is not None and detection.player_team_conf is not None else None
    jersey_num_visibility = f"_jersey_num_v_{detection.player_jersey_num.visible_conf:.1f}" if detection.player_jersey_num is not None else None

    person_image_name = (
      f"{detection.frame_id}_{person_name}_{detection.type_conf:.1f}{team_info}{jersey_num_visibility}.jpg"
      if detection.type_cls is PersonClass.PLAYER
      else
        f"{detection.frame_id}_{person_name}_{detection.type_conf:.1f}.jpg"
        if detection.type_cls is not None
        else f"{detection.frame_id}_person.jpg"
    )
    person_image_destination_path = person_detected_images_folder / person_image_name

    cv2.imwrite(person_image_destination_path, cv2.cvtColor(detection.image, cv2.COLOR_RGB2BGR))

def save_jersey_num_images(
    best_person_detections: list[PersonDetection],
    video_detections_file_path: Path,
  ):
  player_detections = [d for d in best_person_detections if d.type_cls is PersonClass.PLAYER]

  match_detected_images_folder = SAVE_IMAGES_FOLDER / video_detections_file_path.stem

  for detection in player_detections:
    person_detected_images_folder = match_detected_images_folder / "person" / str(detection.id)

    player_image_paths = list(person_detected_images_folder.glob(f"{detection.frame_id}_player_*.jpg"))
    
    if len(player_image_paths) == 0:
      raise Exception(f"Player image 'player_{detection.id}*' does not exist")
    
    if len(player_image_paths) > 1:
      raise Exception(f"More than on player image 'player_{detection.id}*' exists")

    player_image_path = player_image_paths[0]
    player_image = cv2.imread(str(player_image_path))

    is_single_region_detection = len(detection.player_jersey_num.regions) == 1

    for region in detection.player_jersey_num.regions:
      jersey_num_folder = person_detected_images_folder / "jersey_num"
      jersey_num_folder.mkdir(parents=True, exist_ok=True)

      # Draw jersey num bbox on player image
      x1, y1, x2, y2 = region.bbox

      cv2.rectangle(player_image, (x1, y1), (x2, y2), (0, 0, 0), 1 )
      cv2.putText(player_image, f"{region.bbox_conf:.2f}", (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 0), 1, cv2.LINE_AA)
    
      if is_single_region_detection:
        # Save jersey num image
        jersey_num_image_name = (
          f"{detection.frame_id}_{region.num}_{region.num_conf:.1f}.jpg"
          if region.num is not None and region.num_conf is not None
          else f"{detection.frame_id}.jpg"
        )
        jersey_num_image_destination_path = jersey_num_folder / jersey_num_image_name
    
        cv2.imwrite(jersey_num_image_destination_path, cv2.cvtColor(region.image, cv2.COLOR_RGB2BGR))

    cv2.imwrite(player_image_path, player_image)

def save_detected_person_info(person_detections: list[PersonDetection], frames: list[Frame], video_detections_file_path: Path):
  match_detected_person_info_folder = SAVE_DETECTED_PERSON_INFO_FOLDER / video_detections_file_path.stem
  class_results_folder = match_detected_person_info_folder / "class_results"

  class_results_folder.mkdir(parents=True, exist_ok=True)

  frame_lookup = {
    f.id: f
    for f in frames
  }

  for detection in person_detections:
    person_id = detection.id
    frame = frame_lookup[detection.frame_id]

    timestamp = f"{int(frame.timestamp // 60)}:{int(frame.timestamp % 60):02d}.{int((frame.timestamp % 1) * 1000):01d}"
    
    # person info
    person_file_name = f"person_{person_id}.txt"
    person_file_path = match_detected_person_info_folder / person_file_name

    with open(person_file_path, "a", encoding="utf-8") as f:
      person_type = f"{detection.type_cls.name} ({detection.type_conf:.2f})" if detection.type_cls is not None else "Unknown"

      if(detection.type_cls == PersonClass.PLAYER):
        player_team = f"{detection.player_team_info.name} ({detection.player_team_conf:.2f})" if detection.player_team_info is not None else "Unknown"
        player_jersey_num_visible = f"{detection.player_jersey_num_visible} ({detection.player_jersey_num_visible_conf:.2f})" if detection.player_jersey_num_visible is not None else "Unknown"
        player_jersey_num = f"{detection.player_jersey_num} ({detection.player_jersey_num_conf:.2f})" if detection.player_jersey_num is not None else "Unknown"
        player_name = detection.player_name if detection.player_name is not None else "Unknown"

        f.write(f"{timestamp} - type: {person_type} team: {player_team} jersey_num_visible: {player_jersey_num_visible} jersey_num: {player_jersey_num} name: {player_name}\n")
      else:
        f.write(f"{timestamp} - type: {person_type}\n")

    # class_results
    class_results_file_name = f"class_results_{person_id}.txt"
    class_results_file_path = class_results_folder / class_results_file_name

    cached_results: dict[str, list[np.ndarray]] = class_results_cache[person_id]

    with open(class_results_file_path, "a", encoding="utf-8") as f:
      f.write(f"{timestamp} -\n")

      for key, values in cached_results.items():
        f.write(f"  {key}:\n")
        for value in values:
          f.write(f"    {value.round(4).tolist()}\n")

def get_best_person_detections(person_detections: dict[int, list[PersonDetection]]):
  def compute_bbox_area(image: np.ndarray):
    height, width = image.shape[:2]
    return width * height

  def compute_sharpness_score(image: np.ndarray):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

 
  def compute_quality_score(person: PersonDetection):
    area = compute_bbox_area(person.image)
    sharpness = compute_sharpness_score(person.image)

    return area * 0.7 + sharpness * 0.3

  best_person_detections = [
    max(detections, key=lambda d: compute_quality_score(d))
    for detections in person_detections.values()
  ]

  return best_person_detections

def update_frames(frames: list[Frame], detections: list[PersonDetection]):
  frame_detections: dict[int, list[PersonDetection]] = defaultdict(list)

  for detection in detections:
    frame_detections[detection.frame_id].append(
      Person(
        id=detection.id,
        type_cls=detection.type_cls,
        type_conf=detection.type_conf,
        team_cls=detection.player_team_info.cls if detection.player_team_info else None,
        team_conf=detection.player_team_conf,
        player_jersey_num=detection.player_jersey_num.num if detection.player_jersey_num else None,
        player_jersey_conf=detection.player_jersey_num.num_conf if detection.player_jersey_num else None,
        player_name=detection.player_name,
        bbox=detection.bbox
      )
    )

  for frame in frames:
    frame.people = frame_detections[frame.id]

def evaluate_scene_type(results: list[np.ndarray], min_results: int = None):
  cls, conf = evaluate_confidence_weighted_voting(results, SCENE_CLASS_SCENE_THRESHOLDS, SCENE_CLASS_SCENE_MIN_CONFIDENCE, min_results)

  if cls is None:
    return None, None

  return SceneClass(cls), conf

def evaluate_scene_cut(results: list[np.ndarray], min_results: int = None):
  cls, conf = evaluate_confidence_weighted_voting(results, SCENE_CLASS_CUT_THRESHOLDS, SCENE_CLASS_CUT_MIN_CONFIDENCE, min_results)

  if cls is None:
    return None, None

  return SceneCutClass(cls), conf

def evaluate_event_replay(results: list[np.ndarray]):
  if not results:
    return None, None

  conf = float(np.mean(results))
  cls = conf >= EVENT_CLASS_REPLAY_THRESHOLD

  return cls, conf

def evaluate_event_scoring(results: list[np.ndarray]):
  if not results:
    return None, None

  conf = float(np.mean(results))
  cls = conf >= EVENT_CLASS_SCORING_THRESHOLD

  return cls, conf

def evaluate_person_type(results: list[np.ndarray], min_results: int = None):
  cls, conf = evaluate_confidence_weighted_voting(results, PERSON_CLASS_TYPE_THRESHOLDS, PERSON_CLASS_TYPE_MIN_CONFIDENCE, min_results)

  if cls is None:
    return None, None

  return PersonClass(cls), conf

def evaluate_player_side(results: list[np.ndarray], min_results: int = None):
  cls, conf = evaluate_confidence_weighted_voting(results, PERSON_CLASS_SIDE_THRESHOLDS, PERSON_CLASS_SIDE_MIN_CONFIDENCE, min_results)

  if cls is None:
    return None, None

  return SideClass(cls), conf

def evaluate_jersey_num_visible(result: np.ndarray):
  conf = float(np.squeeze(result))
  cls = conf >= PERSON_CLASS_JERSEY_NUM_VISIBLE_THRESHOLD

  return cls, conf

def evaluate_jersey_num(
    digit_10_results: list[np.ndarray],
    digit_1_results: list[np.ndarray],
    digit_length_results: list[np.ndarray],
    conf_results: list[np.ndarray],
    team_jersey_nums: set[int] = None,
  ):
  digit_10_cls, digit_10_conf = evaluate_aggregated_weighted_class_result(
    results=digit_10_results,
    conf_results=conf_results,
    thresholds=JERSEY_NUM_CLASS_DIGIT_10_MODEL_THRESHOLDS,
    min_confidence=JERSEY_NUM_CLASS_DIGIT_10_MIN_CONFIDENCE,
    min_results=JERSEY_NUM_CLASS_MIN_CLASS_RESULTS)
  
  digit_1_cls, digit_1_conf = evaluate_aggregated_weighted_class_result(
    results=digit_1_results,
    conf_results=conf_results,
    thresholds=JERSEY_NUM_CLASS_DIGIT_1_MODEL_THRESHOLDS,
    min_confidence=JERSEY_NUM_CLASS_DIGIT_1_MIN_CONFIDENCE,
    min_results=JERSEY_NUM_CLASS_MIN_CLASS_RESULTS)

  digit_length_cls, digit_length_conf = evaluate_aggregated_weighted_class_result(
      results=digit_length_results,
      conf_results=conf_results,
      thresholds=JERSEY_NUM_CLASS_DIGIT_LENGTH_MODEL_THRESHOLDS,
      min_confidence=JERSEY_NUM_CLASS_DIGIT_LENGTH_MIN_CONFIDENCE,
      min_results=JERSEY_NUM_CLASS_MIN_CLASS_RESULTS)

  if (digit_10_cls is None or digit_1_cls is None or digit_length_cls is None):
    return None, None
  
  conf = min(digit_10_conf, digit_1_conf, digit_length_conf)

  if conf < JERSEY_NUM_CLASS_MIN_CONFIDENCE:
    return None, None

  num = int(digit_10_cls) * 10 + int(digit_1_cls) if digit_length_cls == JERSEY_NUM_DIGIT_LENGTH_2_CLASS else int(digit_1_cls)

  if team_jersey_nums is not None and num not in team_jersey_nums:
    return None, None
  
  return num, conf

def evaluate_confidence_weighted_voting(
    results: list[np.ndarray],
    thresholds: list[float],
    min_confidence: float,
    min_results: int | None = None,
):
    if not results or (min_results and len(results) < min_results):
      return None, None
    
    scores = np.zeros(len(results[0]), dtype=np.float32)

    for result in results:
      cls, conf = evaluate_class_result(
        result,
        thresholds,
        min_confidence,
      )

      if cls is not None:
        scores[cls] += conf

    if scores.sum() == 0:
      return None, None

    scores /= scores.sum()

    cls = np.argmax(scores)
    conf = float(scores[cls])

    return cls, conf

def evaluate_aggregated_weighted_class_result(results: np.ndarray, conf_results: list[float], thresholds: list[float], min_confidence: float, min_results: int = None):
  if not results or (min_results and len(results) < min_results):
    return None, None
  
  scores = np.zeros(len(results[0]))

  for probs, conf in zip(results, conf_results):
    scores += probs * conf

  scores = scores / scores.sum()

  return evaluate_class_result(scores, thresholds, min_confidence)

def evaluate_class_result(result: np.ndarray, thresholds: list[float], min_confidence: float):
  valid_classes = [
    (i, float(conf)) for i, (conf, thr) in enumerate(zip(result, thresholds))
    if conf >= thr
  ]

  if len(valid_classes) == 0:
    return None, None

  cls, conf = max(valid_classes, key=lambda x: x[1])

  if conf < min_confidence:
    return None, None

  return cls, conf

def update_all_queue_state():
  for queue_name in QueueNames:
    update_queue_state(queue_name)

def update_queue_state(queue_name: QueueNames):
  queue = QUEUES[queue_name]

  dashboard_state.queues[queue_name] = (queue.qsize(), queue.maxsize)

def update_metric_fps(cache: TTLCache, frames: list[Frame | FrameInfo]):
  if not frames:
    return

  frames_count = frames[-1].id - frames[0].id + 1

  cache[frames[0].id] = frames_count

def calculate_all_metrics_fps():
  video_state = dashboard_state.video

  video_state.decode_video_fps = calculate_metric_fps(decode_video_fps_cache)
  video_state.classify_scene_fps = calculate_metric_fps(classify_scene_fps_cache)
  video_state.classify_event_fps = calculate_metric_fps(classify_event_fps_cache)
  video_state.detect_people_fps = calculate_metric_fps(detect_people_fps_cache)
  video_state.track_people_fps = calculate_metric_fps(track_people_fps_cache)
  video_state.classify_people_fps = calculate_metric_fps(classify_people_fps_cache)
  video_state.detect_jersey_num_fps = calculate_metric_fps(detect_jersey_num_region_fps_cache)
  video_state.classify_jersey_num_fps = calculate_metric_fps(classify_jersey_num_fps_cache)
  video_state.process_detections_fps = calculate_metric_fps(process_detections_fps_cache)

def calculate_metric_fps(fps_cache: TTLCache):
  fps_cache.expire()
          
  frames_count = sum(
    fps_cache.values()
  )

  return frames_count / fps_cache.ttl

def update_video_detected_frames(frames: list[Frame | FrameInfo]):
  if not frames:
    return

  last_frame = frames[-1]

  dashboard_state.video.current_seconds = last_frame.timestamp
  dashboard_state.video.current_frame = last_frame.id

def get_video_detections_file_path(file_name: str):
  return VIDEO_DETECTIONS_PATH / f"{sanitize_filename(file_name)}.jsonl"

def load_models():
  global person_detection_model
  global jersey_num_region_detection_model
  global scene_class_model
  global event_class_model
  global person_class_model
  global jersey_num_class_model
  global person_tracker

  with models_lock:
    add_log_entry("[blue]Loading models...[/blue]")

    model_paths = model_manager.model_paths

    try:
      scene_class_model = create_inference_model(model_paths[ModelType.SCENE_CLASS])
      event_class_model = create_inference_model(model_paths[ModelType.EVENT_CLASS])
      person_detection_model = YoloDetector(model_paths[ModelType.PERSON_DETECTION])
      person_tracker = create_person_tracker(model_paths[ModelType.PERSON_TRACK])
      person_class_model = create_inference_model(model_paths[ModelType.PERSON_CLASS])
      jersey_num_region_detection_model = YoloDetector(model_paths[ModelType.JERSEY_NUM_REGION_DETECTION])
      jersey_num_class_model = create_inference_model(model_paths[ModelType.JERSEY_NUM_CLASS])
    except Exception:
      _unload_models_unlocked()
      raise

    add_log_entry("[green]Models loaded[/green]")

def unload_models():
  with models_lock:
    _unload_models_unlocked()

def _unload_models_unlocked():
  global person_detection_model
  global jersey_num_region_detection_model
  global scene_class_model
  global event_class_model
  global person_class_model
  global jersey_num_class_model
  global person_tracker

  has_loaded_models = any(
    model is not None
    for model in (
      person_detection_model,
      jersey_num_region_detection_model,
      scene_class_model,
      event_class_model,
      person_class_model,
      jersey_num_class_model,
      person_tracker,
    )
  )

  if not has_loaded_models:
    return

  add_log_entry("[blue]Unloading models...[/blue]")

  for model in (
    person_detection_model,
    jersey_num_region_detection_model,
    scene_class_model,
    event_class_model,
    person_class_model,
    jersey_num_class_model,
    person_tracker,
  ):
    if model is not None:
      model.close()

  person_detection_model = None
  jersey_num_region_detection_model = None
  scene_class_model = None
  event_class_model = None
  person_class_model = None
  jersey_num_class_model = None
  person_tracker = None
  person_ids_by_track_id.clear()

  gc.collect()

  if torch.cuda.is_available():
    torch.cuda.empty_cache()

  add_log_entry("[green]Models unloaded[/green]")