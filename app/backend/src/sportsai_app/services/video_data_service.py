from contextlib import closing
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from sportsai_app.providers.video_detections_provider import VideoDetectionsProvider
from sportsai_app.types import FrameInfo
from sportsai_model.models.scene_class_model import SceneCutClass

class EventType(StrEnum):
  SCORING = "scoring"

@dataclass
class EventData:
  type: EventType
  timestamp: float
  scene_start_timestamp: float
  scene_end_timestamp: float
  replays: list["EventData"] = field(default_factory=list)

  def to_event_info(self, include_replays: bool):
    return EventInfo(
      type=self.type,
      timestamp=self.timestamp,
      start_timestamp=self.scene_start_timestamp,
      end_timestamp=self.replays[-1].scene_end_timestamp if include_replays and self.replays else self.scene_end_timestamp
    )

@dataclass
class EventInfo:
  type: EventType
  timestamp: float
  start_timestamp: float
  end_timestamp: float

class VideoDataService:
  def __init__(self, video_detections_file_path: Path, is_processing_video: bool):
    self.detections_provider = VideoDetectionsProvider(video_detections_file_path)
    self.is_processing_video = is_processing_video
    self.next_frame_position: int = None
    self.previous_frame: FrameInfo = None
    self.previous_scoring: EventData = None
    self.events: list[EventData] = None

  def find_video_detected_events(self, event_type: EventType, include_replays: bool):
    self._analyse_video()

    return [event.to_event_info(include_replays) for event in self.events if event.type == event_type]

  def _analyse_video(self):
    if self.events is None:
      self.events = []
    elif self.next_frame_position is None:
      return

    current_scene_start_timestamp: float = None
    current_scoring_timestamp: float = None
    current_scoring_is_replay: bool = None
    current_scoring_scene_start_timestamp: float = None
    current_scoring_scene_end_timestamp: float = None
    is_scoring = False

    with closing(self.detections_provider.get_detected_frames(from_position=self.next_frame_position)) as frames_generator:
      next_frame_position = self.next_frame_position

      for frame, next_frame_position in frames_generator:
        previous_frame_cut = SceneCutClass(self.previous_frame.scene_cut_cls) if self.previous_frame is not None and self.previous_frame.scene_cut_cls is not None else None
        current_frame_cut = SceneCutClass(frame.scene_cut_cls) if frame.scene_cut_cls is not None else None

        if (
          current_scene_start_timestamp is None or
          current_frame_cut != previous_frame_cut and current_frame_cut == SceneCutClass.HARD or
          previous_frame_cut in [SceneCutClass.DISSOLVE, SceneCutClass.FADE, SceneCutClass.OTHER] and self._is_frame_cut_none(current_frame_cut)
        ):
          current_scene_start_timestamp = frame.timestamp

        if current_scoring_scene_start_timestamp is not None:
          if (
            current_frame_cut != previous_frame_cut and current_frame_cut == SceneCutClass.HARD or
            self._is_frame_cut_none(previous_frame_cut) and current_frame_cut in [SceneCutClass.DISSOLVE, SceneCutClass.FADE, SceneCutClass.OTHER]
          ):
            current_scoring_scene_end_timestamp = self.previous_frame.timestamp

            self._create_and_add_scoring(
              timestamp=current_scoring_timestamp,
              scene_start_timestamp=current_scoring_scene_start_timestamp,
              scene_end_timestamp=current_scoring_scene_end_timestamp,
              is_replay=current_scoring_is_replay,
            )

            current_scoring_scene_start_timestamp = None
            current_scoring_scene_end_timestamp = None
            current_scoring_timestamp = None
            current_scoring_is_replay = None

        current_frame_is_scoring = bool(frame.scoring_cls) if frame.scoring_cls is not None else False
        current_frame_is_replay = bool(frame.replay_cls) if frame.replay_cls is not None else False
        
        if current_frame_is_scoring:
          if not is_scoring:
            current_scoring_scene_start_timestamp = current_scene_start_timestamp
            current_scoring_timestamp = frame.timestamp
            current_scoring_is_replay = current_frame_is_replay
            is_scoring = True
        else:
          is_scoring = False

        self.previous_frame = frame

      if current_scoring_scene_start_timestamp is not None:
        current_scoring_scene_end_timestamp = self.previous_frame.timestamp

        self._create_and_add_scoring(
          timestamp=current_scoring_timestamp,
          scene_start_timestamp=current_scoring_scene_start_timestamp,
          scene_end_timestamp=current_scoring_scene_end_timestamp,
          is_replay=current_scoring_is_replay,
        )

      self.next_frame_position = next_frame_position if self.is_processing_video else None

  def _create_and_add_scoring(self, timestamp: float, scene_start_timestamp: float, scene_end_timestamp: float, is_replay: bool):
    current_scoring = EventData(
      type=EventType.SCORING,
      timestamp=timestamp,
      scene_start_timestamp=scene_start_timestamp,
      scene_end_timestamp=scene_end_timestamp,
    )

    if is_replay:
      self.previous_scoring.replays.append(current_scoring)
    else:
      self.events.append(current_scoring)

      self.previous_scoring = current_scoring
  
  def _is_frame_cut_none(self, frame_cut: SceneCutClass | None):
    return frame_cut is None or frame_cut == SceneCutClass.NONE
