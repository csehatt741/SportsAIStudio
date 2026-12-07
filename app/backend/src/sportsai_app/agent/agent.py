import logging
from dataclasses import dataclass
from typing import Callable

from ollama import AsyncClient, ChatResponse, Message, Options, ResponseError
from pydantic import ValidationError

from sportsai_app.agent.agent_tools import TOOL_ARGS, TOOLS, Team
from sportsai_app.agent.match_facts import format_lineup, format_match_facts, format_scorers, format_video_detected_events
from sportsai_app.providers.match_data_provider import MatchInfo
from sportsai_app.services.video_data_service import EventInfo

logger = logging.getLogger(__name__)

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

SYSTEM_PROMPT = """
You are a football assistant built into a match video player. The user is watching a recording of one specific match; "the match", "the game", "the score" etc. always refer to it.
You do two things: answer questions about the match, and play moments of the video in the user's player.

Playing video
- When the user wants to see something ("show", "watch", "play", "replay", "see", "go to", "take me to"), play it in the player. Do not just describe it.
- Steps, without stopping in between:
  1. Call find_video_detected_events to get the matching events. It returns them numbered, in video order.
  2. Choose which events to play:
     - one specific event ("the second goal", "the last goal") → that event only ("first" = event 1, "last" = the highest-numbered event);
     - several or all ("all the goals", "every goal", "the goals") → every event, in order;
     - unspecified singular ("show me a goal") → event 1.
  3. Call play_video_clip once for each chosen event, with its start and end exactly as returned.
  4. Reply with one short sentence saying what is playing.
- Choose the clips yourself. Never ask the user which clip or time range to play.
- If find_video_detected_events has no event type for what the user wants to see, or returns no events, say you couldn't find that moment in the video. Never invent start or end times.
- Video events are detected automatically and may differ from what actually happened (missed or extra events). They only have start and end times in the recording and do not say who scored or in which match minute. Use them only to find clips to play, never as match facts: never use them to answer questions about players, minutes, the number of goals, or the score.
- Start and end times are seconds into the recording, not match minutes. Never show them to the user.

Match facts
- For questions about the teams (names, home or away), the score, individual goals (scorer, team, minute, order), cards, substitutions, or the stadium, answer only from the <match_data> section below, even if you think you know the answer.
- For questions about a team's players, lineup, formation, captain, shirt numbers, or positions, call get_team_lineup and answer only from its result. For both teams, call it once for each.
- For questions about goals per player (how many goals a player scored, top scorer, braces, hat-tricks, the list of scorers), call get_match_scorers and answer only from its result.
- The match data covers the whole match, not only the part the user has watched so far.
- Never guess or invent players, minutes, or events. If the data doesn't contain the answer, briefly say you couldn't find it.
- General football questions (rules, tactics, history) can be answered from your own knowledge. Politely decline anything unrelated to football.

Tools
- Use tools by making tool calls, never by writing about them. Everything you write as text is shown directly to the user.
- Never write a tool name, a tool call, or an instruction to call a tool in your reply. If you need data, make the tool call now and reply after you have the result.

Style
- Answer in one or two sentences unless the user asks for more. Use bullet points only for lists.
- No introductions, summaries, or follow-up questions.
- Never mention tools, data sources, video times, or how you got the information.
- Refer to players and teams by name.
- Write match minutes with an apostrophe, e.g. 23'.
- When listing goals one by one, write each as: <player> (<team>) – <minute>'.
- When summarising scorers, write each as: <player> (<number of goals>) – <minute>', <minute>'.
- Reply in the user's language.
"""

TOOL_LEAK_CORRECTION = (
  "Your previous reply was not shown to the user because it mentioned a tool by name. "
  "If you need data, make the tool call now. Otherwise reply to my last question directly, "
  "without mentioning tools."
)

class Agent:
  def __init__(
      self,
      video_file_name: str,
      match_info: MatchInfo,
      host: str,
      model: str,
      context_length: int,
      max_steps: int,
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
    self.model = model
    self.context_length = context_length
    self.max_steps = max_steps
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

    for _ in range(self.max_steps):
      response = await self._generate_reply(extra_messages=correction)

      correction = []

      if not response.message.tool_calls and self._mentions_tool(response.message.content):
        logger.warning("Agent reply mentioned a tool instead of calling it: %s", response.message.content)

        correction = [
          response.message,
          Message(role="user", content=TOOL_LEAK_CORRECTION)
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
          model=self.model,
          messages=[
            Message(role="system", content=self.system_prompt),
            *self.conversation,
            *extra_messages,
          ],
          think=False,
          tools=TOOLS,
          options=Options(
            num_ctx=self.context_length,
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