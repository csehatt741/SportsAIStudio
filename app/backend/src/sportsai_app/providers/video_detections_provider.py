import json
from pathlib import Path
from typing import TextIO

from sportsai_app.shared_types import Detection, FrameInfo, HeaderInfo

class VideoDetectionsProvider:
  PERSISTED_FRACTION_DIGITS = 2

  def __init__(self, video_detections_file_path: Path):
    self.video_detections_file_path = video_detections_file_path

  def get_detected_frames(
    self,
    from_position: int | None = None,
    from_timestamp: float | None = None,
  ):
    with open(self.video_detections_file_path, "r", encoding="utf-8") as detections_file:
      line = detections_file.readline()
      header = HeaderInfo.model_validate(json.loads(line))

      if from_position:
        detections_file.seek(from_position)

      current_scene_detections: dict[int, Detection] = None

      while True:
        position = detections_file.tell()
        line = detections_file.readline()

        if not line:
          return

        frame_info = FrameInfo.model_validate(json.loads(line))

        if from_timestamp and frame_info.timestamp < from_timestamp:
          continue

        if current_scene_detections is None or frame_info.is_new_scene:
          current_scene_detections = self._get_scene_detections(detections_file, header, scene_first_frame=frame_info)

        frame_info.detections = [
          current_scene_detections[detection.id].model_copy(update={"bbox": detection.bbox})
          for detection in frame_info.detections
        ]

        yield frame_info, position

  def get_last_detected_frame(self):
    last_frame_info: FrameInfo = None

    with open(self.video_detections_file_path, "r", encoding="utf-8") as detections_file:
      next(detections_file) # skip header info

      for line in detections_file:
        last_frame_info = FrameInfo.model_validate(json.loads(line))

    return last_frame_info

  def persist_frames(self, frames: list[FrameInfo]):
    if not frames:
      return

    def round_floats(value, digits=VideoDetectionsProvider.PERSISTED_FRACTION_DIGITS):
      if isinstance(value, float):
          return round(value, digits)
      if isinstance(value, dict):
          return {k: round_floats(v, digits) for k, v in value.items()}
      if isinstance(value, list):
          return [round_floats(v, digits) for v in value]

      return value

    with open(self.video_detections_file_path, "a", encoding="utf-8") as detections_file:
      for frame in frames:
        data = round_floats(frame.model_dump(by_alias=True, exclude_none=True))
        line = json.dumps(data, separators=(',', ':')) + "\n"
        detections_file.write(line)

  def _get_scene_detections(self, detections_file: TextIO, header: HeaderInfo, scene_first_frame: FrameInfo):
    frame_position = detections_file.tell()
    
    scene_detections = {
      detection.id: detection
      for detection in scene_first_frame.detections
    }

    for line in detections_file:
      frame = FrameInfo.model_validate(json.loads(line))

      if frame.is_new_scene:
        break

      for detection in frame.detections:
        scene_detections[detection.id] = detection

    for detection in scene_detections.values():
      if detection.player_jersey_num:
        team = header.match.home if detection.team_cls == header.match.home.cls else header.match.away
        player = team.squad[detection.player_jersey_num]

        detection.player_id = player.id
        detection.player_name = VideoDetectionsProvider._abbreviate_person_first_name(player.name)
    
    detections_file.seek(frame_position)

    return scene_detections

  @staticmethod
  def _abbreviate_person_first_name(name: str):
    parts = name.split()
    if len(parts) < 2:
      return name

    return f"{parts[0][0]}. {' '.join(parts[1:])}"