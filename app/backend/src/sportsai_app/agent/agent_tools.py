from enum import StrEnum

from ollama import Tool
from pydantic import BaseModel, Field, model_validator

from sportsai_app.services.video_data_service import EventType

class Team(StrEnum):
  HOME = "home"
  AWAY = "away"

class GetTeamLineupArgs(BaseModel):
  team: Team

class GetMatchScorersArgs(BaseModel):
  pass

class FindVideoDetectedEventsArgs(BaseModel):
  event_type: EventType
  include_replays: bool = True

class PlayVideoClipArgs(BaseModel):
  start: float = Field(ge=0)
  end: float

  @model_validator(mode="after")
  def check_start_before_end(self):
    if self.end <= self.start:
      raise ValueError("end must be greater than start")

    return self

TOOLS = [
  Tool(
    type="function",
    function=Tool.Function(
      name="get_team_lineup",
      description=(
        "Get one team's lineup for this match: the team's formation, and each player's shirt number, "
        "name, position, and whether they are captain. "
        "<match_data> says which team is home and which is away. "
        "Call this for questions about a team's players, lineup, formation, captain, shirt numbers, or positions. "
        "For a question about both teams, call it once for each team."
      ),
      parameters=Tool.Function.Parameters(
        type="object",
        properties={
          "team": Tool.Function.Parameters.Property(
            type="string",
            enum=[team.value for team in Team],
            description="Which team: 'home' or 'away'.",
          ),
        },
        required=["team"],
      ),
    ),
  ),
  Tool(
    type="function",
    function=Tool.Function(
      name="get_match_scorers",
      description=(
        "Get the goals per player for this match: each scorer with their team, how many goals they scored, "
        "and the match minute of each goal. Says 'No goals.' if nobody scored. "
        "Call this for questions about how many goals a player scored, top scorers, braces, hat-tricks, or the list of scorers. "
        "For a specific goal by order or minute (e.g. 'the second goal'), use the numbered goals in <match_data> instead."
      ),
      parameters=Tool.Function.Parameters(type="object", properties={}, required=[]),
    ),
  ),
  Tool(
    type="function",
    function=Tool.Function(
      name="find_video_detected_events",
      description=(
        "Find moments of one type in the video recording the user is watching, as automatically detected from the video. "
        "Returns them as a numbered list in video order, each with 'start' and 'end': where the clip showing the moment "
        "starts and ends, in seconds from the start of the video (not match minutes). "
        "Detection is imperfect: real events can be missed and extra ones can be detected, so the detected events may differ "
        "from what actually happened in the match. Never use them as match facts: do not count them, and do not use them to "
        "answer how many goals were scored, the score, or anything else about the match; use <match_data> and the other tools for that. "
        "Use them only to locate clips to play in the video. "
        "Events say nothing about players, teams, or match minutes. "
        "Event types: 'scoring' (a goal being scored). "
        "Call this when the user wants to see a moment in the video, then call play_video_clip with the chosen event's start and end."
      ),
      parameters=Tool.Function.Parameters(
        type="object",
        properties={
          "event_type": Tool.Function.Parameters.Property(
            type="string",
            enum=[event_type.value for event_type in EventType],
            description="Type of event to find.",
          ),
          "include_replays": Tool.Function.Parameters.Property(
            type="boolean",
            description="If true, each event's clip is extended to also cover its replays. Defaults to true.",
          ),
        },
        required=["event_type"],
      ),
    ),
  ),
  Tool(
    type="function",
    function=Tool.Function(
      name="play_video_clip",
      description=(
        "Play a clip of the video in the user's player, from 'start' to 'end'. "
        "Use the 'start' and 'end' of an event returned by find_video_detected_events, exactly as returned; "
        "call find_video_detected_events first if you don't have them. Never invent timestamps. "
        "All times are seconds from the start of the video, not match minutes. "
        "Call this when the user wants to see, watch, show, or replay a moment. "
        "To show several moments (e.g. all goals), call it once per clip, in the order they should play; "
        "the clips play back to back and the player pauses after the last one."
      ),
      parameters=Tool.Function.Parameters(
        type="object",
        properties={
          "start": Tool.Function.Parameters.Property(
            type="number",
            description="Clip start in seconds from the start of the video.",
          ),
          "end": Tool.Function.Parameters.Property(
            type="number",
            description="Clip end in seconds from the start of the video. Must be greater than start.",
          ),
        },
        required=["start", "end"],
      ),
    ),
  ),
]

TOOL_ARGS: dict[str, type[BaseModel]] = {
  "get_team_lineup": GetTeamLineupArgs,
  "get_match_scorers": GetMatchScorersArgs,
  "find_video_detected_events": FindVideoDetectedEventsArgs,
  "play_video_clip": PlayVideoClipArgs,
}

