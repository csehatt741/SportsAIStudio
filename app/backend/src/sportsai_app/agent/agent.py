import logging
from dataclasses import dataclass
from typing import Callable

from ollama import AsyncClient, ChatResponse, Message, Options, ResponseError
from pydantic import ValidationError

from sportsai_app.agent.agent_tools import TOOL_ARGS, TOOLS, Team
from sportsai_app.agent.match_facts import format_lineup, format_match_facts, format_scorers, format_video_detected_events
from sportsai_app.agent.prompts import SYSTEM_PROMPT, TOOL_LEAK_CORRECTION_PROMPT
from sportsai_app.providers.match_data_provider import MatchInfo
from sportsai_app.services.video_data_service import EventInfo

logger = logging.getLogger(__name__)

MODEL = "lfm3:1.7b"
CONTEXT_LENGTH = 16384
MAX_STEPS = 10
MAX_GENERATION_ATTEMPTS = 3
RETRY_TEMPERATURE = 0.6

@dataclass
class PlayVideoClipAction:
  start: float
  end: float

@dataclass
class AgentReply:
  message: str
  actions: list[PlayVideoClipAction]

class Agent:
  def __init__(
      self,
      video_file_name: str,
      match_info: MatchInfo,
      host: str,
      find_video_detected_events: Callable[..., list[EventInfo]]
    ):
    tool_handlers = {
      "get_team_lineup": self._get_team_lineup,
      "get_match_scorers": self._get_match_scorers,
      "find_video_detected_events": lambda event_type, include_replays: format_video_detected_events(event_type, find_video_detected_events(event_type, include_replays)),
      "play_video_clip": self._play_video_clip,
    }

    self.video_file_name = video_file_name
    self.match_info = match_info
    self.client = AsyncClient(host=host)
    self.conversation: list[Message] = []
    self.tool_handlers = tool_handlers
    self.pending_actions: list[PlayVideoClipAction] = []
    self.system_prompt = f"{SYSTEM_PROMPT}\n<match_data>{format_match_facts(match_info)}</match_data>"

  @property
  def get_video_file_name(self):
    return self.video_file_name

  async def chat(self, message: str) -> AgentReply:
    self.conversation.append(Message(role="user", content=message))
    self.pending_actions = []

    correction: list[Message] = []

    for _ in range(MAX_STEPS):
      response = await self._generate_reply(extra_messages=correction)

      correction = []

      if not response.message.tool_calls and self._mentions_tool(response.message.content):
        logger.warning("Agent reply mentioned a tool instead of calling it: %s", response.message.content)

        correction = [
          response.message,
          Message(role="user", content=TOOL_LEAK_CORRECTION_PROMPT)
        ]

        continue

      self.conversation.append(response.message)

      if not response.message.tool_calls:
        return AgentReply(message=response.message.content, actions=self.pending_actions)

      for tool_call in response.message.tool_calls:
        output = self._call_tool(tool_call.function.name, tool_call.function.arguments)

        self.conversation.append(Message(role="tool", content=output, tool_name=tool_call.function.name))

    raise RuntimeError("Maximum agent execution steps exceeded")

  async def _generate_reply(self, extra_messages: list[Message]) -> ChatResponse:
    for attempt in range(MAX_GENERATION_ATTEMPTS):
      try:
        return await self.client.chat(
          model=MODEL,
          messages=[
            Message(role="system", content=self.system_prompt),
            *self.conversation,
            *extra_messages,
          ],
          think=False,
          tools=TOOLS,
          options=Options(
            num_ctx=CONTEXT_LENGTH,
            temperature=RETRY_TEMPERATURE if attempt > 0 else None,
          ),
        )
      except ResponseError as e:
        if e.status_code < 500 or attempt == MAX_GENERATION_ATTEMPTS - 1:
          raise

        logger.warning("Agent generation failed (attempt %d/%d): %s", attempt + 1, MAX_GENERATION_ATTEMPTS, e.error)

    raise AssertionError("unreachable")

  def _mentions_tool(self, content: str | None) -> bool:
    if content is None:
      return False

    return any(name in content for name in self.tool_handlers)

  def _call_tool(self, name: str, arguments: dict | None) -> str:
    tool_handler = self.tool_handlers.get(name)
    args_model = TOOL_ARGS.get(name)

    if tool_handler is None or args_model is None:
      return f"Error: unknown tool '{name}'. Available tools: {', '.join(self.tool_handlers)}."

    try:
      args = args_model.model_validate(arguments or {})
    except ValidationError as e:
      errors = "; ".join(
        f"{'.'.join(str(loc) for loc in error['loc']) or 'arguments'}: {error['msg']}"
        for error in e.errors(include_url=False)
      )
      return f"Error: invalid arguments for '{name}': {errors}. Fix the arguments and call the tool again."

    return tool_handler(**args.model_dump())

  def _get_team_lineup(self, team: Team):
    team_info = self.match_info.home if team == Team.HOME else self.match_info.away

    return "\n".join(format_lineup(team_info))

  def _get_match_scorers(self):
    return "\n".join(format_scorers(self.match_info))

  def _play_video_clip(self, start: float, end: float):
    self.pending_actions.append(PlayVideoClipAction(start, end))

    return "Clip is now playing in the user's player."