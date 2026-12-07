from dataclasses import dataclass, field
from datetime import timedelta

from rich.layout import Layout
from rich.panel import Panel
from rich.progress import ProgressBar
from rich.table import Table
from rich.text import Text

@dataclass
class VideoState:
  filename: str
  resolution: tuple[int, int]
  duration_seconds: float
  current_seconds: float
  total_frames: int
  current_frame: int
  video_fps: float
  decode_video_fps: float
  classify_scene_fps: float
  classify_event_fps: float
  detect_people_fps: float
  track_people_fps: float
  classify_people_fps: float
  detect_jersey_num_fps: float
  classify_jersey_num_fps: float
  process_detections_fps: float

@dataclass
class ParamsState:
  frame_id_increment: float

@dataclass
class DashboardState:
  video: VideoState = None
  params: ParamsState = None
  queues: dict[str, tuple[int, int]] = field(default_factory=dict)
  logs: list[str] = field(default_factory=list)

def create_dashboard():
  layout = Layout()
  layout.split_column(
    Layout(name="top", size=14),
    Layout(name="logs"),
  )

  layout["top"].split_row(
    Layout(name="video", ratio=3),
    Layout(name="right", ratio=1),
  )

  layout["right"].split_column(
    Layout(name="params", size=4),
    Layout(name="queues"),
  )

  layout["video"].update(
    create_video_panel()
  )

  layout["params"].update(
    create_params_panel()
  )

  layout["queues"].update(
    create_queues_panel(queues={})
  )
  
  layout["logs"].update(
    create_logs_panel(logs=[])
  )

  return layout

def create_video_panel(
  filename: str = None,
  resolution: tuple[int, int] = None,
  duration_seconds: float = None,
  current_seconds: float = None,
  total_frames: int = None,
  frame: int = None,
  video_fps: float = None,
  decode_video_fps: float = None,
  classify_scene_fps: float = None,
  classify_event_fps: float = None,
  detect_people_fps: float = None,
  track_people_fps: float = None,
  classify_people_fps: float = None,
  detect_jersey_num_reg_fps: float = None,
  classify_jersey_num_fps: float = None,
  process_detections_fps: float = None,
):
  table = Table.grid(padding=(0, 2))
  table.add_column(style="cyan", justify="left")
  table.add_column()

  if resolution:
    width, height = resolution
  else:
    width = height = None

  if frame is not None and total_frames is not None:
    progress = frame / total_frames * 100
  else:
    progress = None

  decode_video_fps_color = calculate_fps_color(decode_video_fps, video_fps)
  classify_scene_fps_color = calculate_fps_color(classify_scene_fps, video_fps)
  classify_event_fps_color = calculate_fps_color(classify_event_fps, video_fps)
  detect_people_fps_color = calculate_fps_color(detect_people_fps, video_fps)
  track_people_fps_color = calculate_fps_color(track_people_fps, video_fps)
  classify_people_fps_color = calculate_fps_color(classify_people_fps, video_fps)
  detect_jersey_num_reg_fps_color = calculate_fps_color(detect_jersey_num_reg_fps, video_fps)
  classify_jersey_num_fps_color = calculate_fps_color(classify_jersey_num_fps, video_fps)
  process_detections_fps_color = calculate_fps_color(process_detections_fps, video_fps)

  table.add_row("File:", filename)
  table.add_row("Info:", f"{width}x{height} / {video_fps:.0f} FPS" if width is not None and height is not None and video_fps is not None else None)
  table.add_row("Decode Video:", f"[{decode_video_fps_color}]{decode_video_fps:.0f} FPS[/{decode_video_fps_color}]" if decode_video_fps is not None and decode_video_fps_color is not None else None)
  table.add_row("Classify Scene:", f"[{classify_scene_fps_color}]{classify_scene_fps:.0f} FPS[/{classify_scene_fps_color}]" if classify_scene_fps is not None and classify_scene_fps_color is not None else None)
  table.add_row("Classify Event:", f"[{classify_event_fps_color}]{classify_event_fps:.0f} FPS[/{classify_event_fps_color}]" if classify_event_fps is not None and classify_event_fps_color is not None else None)
  table.add_row("Detect People:", f"[{detect_people_fps_color}]{detect_people_fps:.0f} FPS[/{detect_people_fps_color}]" if detect_people_fps is not None and detect_people_fps_color is not None else None)
  table.add_row("Track People:", f"[{track_people_fps_color}]{track_people_fps:.0f} FPS[/{track_people_fps_color}]" if track_people_fps is not None and track_people_fps_color is not None else None)
  table.add_row("Classify People:", f"[{classify_people_fps_color}]{classify_people_fps:.0f} FPS[/{classify_people_fps_color}]" if classify_people_fps is not None and classify_people_fps_color is not None else None)
  table.add_row("Detect Jersey Num Reg:", f"[{detect_jersey_num_reg_fps_color}]{detect_jersey_num_reg_fps:.0f} FPS[/{detect_jersey_num_reg_fps_color}]" if detect_jersey_num_reg_fps is not None and detect_jersey_num_reg_fps_color is not None else None)
  table.add_row("Classify Jersey Num:", f"[{classify_jersey_num_fps_color}]{classify_jersey_num_fps:.0f} FPS[/{classify_jersey_num_fps_color}]" if classify_jersey_num_fps is not None and classify_jersey_num_fps_color is not None else None)
  table.add_row("Process Detections:", f"[{process_detections_fps_color}]{process_detections_fps:.0f} FPS[/{process_detections_fps_color}]" if process_detections_fps is not None and process_detections_fps_color is not None else None)
  table.add_row("Duration:", f"{str(timedelta(seconds=int(current_seconds)))} / {str(timedelta(seconds=int(duration_seconds)))}" if current_seconds is not None and duration_seconds is not None else None)

  frame_info = Table.grid(expand=True)
  frame_info.add_column()
  frame_info.add_column(justify="right")

  frame_info.add_row(
    ProgressBar(total=100, completed=progress),
    Text(f" {frame:,} / {total_frames:,} ({progress:.1f}%)"),
  ) if frame is not None and total_frames is not None and progress is not None else None

  table.add_row("Frame:", frame_info)

  return Panel(
    table,
    title="Video",
    border_style="blue",
  )

def calculate_fps_color(current_fps: float, min_fps: float):
  if current_fps is None or min_fps is None:
    return None

  if current_fps < min_fps:
    return "red"
  elif current_fps < min_fps * 1.15:
    return "yellow"
  else:
    return "green"

def create_params_panel(
  frame_id_increment: float = None,
):
  table = Table.grid(padding=(0, 2))
  table.add_column(style="yellow", justify="left")
  table.add_column()

  table.add_row("Frame ID increment:", f"{frame_id_increment:.1f}" if frame_id_increment else "")

  return Panel(
    table,
    title="Parameters",
    border_style="yellow",
  )

def create_queues_panel(queues: dict[str, tuple[int, int]]):
  table = Table(box=None)
  table.add_column("Queue", header_style="red", style="red", justify="left")
  table.add_column("Size", header_style="red", style="red", justify="left")
  table.add_column()

  for name, (size, capacity) in queues.items():
    usage = 100 * size / capacity if capacity else 0

    if usage <= 75:
      color_tag = "[green]"
    elif usage <= 90:
      color_tag = "[yellow]"
    else:
      color_tag = "[red]"

    table.add_row(
      name,
      f"{color_tag}{size}/{capacity}[/]",
    )

  return Panel(table, title="Queues", border_style="red")

def create_logs_panel(logs: list[str], max_lines: int = 20):
  table = Table.grid(padding=(0, 1))
  table.add_column(style="green", justify="left")

  for log in logs[:max_lines]:
    table.add_row(log)

  return Panel(
    table,
    title="Logs",
    border_style="green",
  )
