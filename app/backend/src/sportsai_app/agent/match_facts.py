from sportsai_app.providers.match_data_provider import CardInfo, EventType, GoalInfo, MatchInfo, PlayerInfo, SubstitutionInfo, TeamInfo
from sportsai_app.services.video_data_service import EventInfo, EventType as VideoEventType

# Turns match data into short, pre-sorted plain text for the system prompt. Small models struggle to
# merge and sort nested JSON (e.g. "who scored the third goal" across both teams), so everything the
# model might need to work out is already worked out here: events are merged across teams, sorted
# by minute, numbered, and written in the format the reply should use.

def format_match_facts(match_info: MatchInfo) -> str:
  home, away = match_info.home, match_info.away

  lines = [
    f"Match: {home.name} (home) vs {away.name} (away)",
    f"Final score: {home.name} {home.score}–{away.score} {away.name}",
    f"Stadium: {match_info.stadium_name}",
    "",
    *_format_numbered_events("Goals in match order", _sorted_events(match_info, GoalInfo), format_goal, "No goals."),
    "",
    *_format_numbered_events("Cards in match order", _sorted_events(match_info, CardInfo), format_card, "No cards."),
    "",
    *_format_numbered_events("Substitutions in match order", _sorted_events(match_info, SubstitutionInfo), format_substitution, "No substitutions."),
  ]

  return "\n".join(lines)

def format_goal(team: TeamInfo, goal: GoalInfo) -> str:
  return f"{goal.player.name} ({team.name}) – {_format_minute(goal.minutes)}"

def format_card(team: TeamInfo, card: CardInfo) -> str:
  card_name = "yellow card" if card.type == EventType.YELLOW_CARD else "red card"

  return f"{card.player.name} ({team.name}) – {card_name} – {_format_minute(card.minutes)}"

def format_substitution(team: TeamInfo, substitution: SubstitutionInfo) -> str:
  return (
    f"{team.name} – {_format_minute(substitution.minutes)} – "
    f"{substitution.player_on.name} on, {substitution.player_off.name} off"
  )

def format_scorers(match_info: MatchInfo) -> list[str]:
  scorers: dict[tuple[str, str], list] = {}

  for team, goal in _sorted_events(match_info, GoalInfo):
    scorers.setdefault((goal.player.name, team.name), []).append(goal.minutes)

  if not scorers:
    return ["Scorers: No goals."]

  return [
    "Scorers:",
    *(
      f"- {player_name} ({team_name}) – {len(minutes)} goal{'s' if len(minutes) > 1 else ''} – {', '.join(_format_minute(m) for m in minutes)}"
      for (player_name, team_name), minutes in scorers.items()
    ),
  ]

def format_lineup(team: TeamInfo) -> list[str]:
  return [
    f"{team.name} players (formation {team.formation}):",
    *(f"- {format_player(player)}" for player in team.players),
  ]

def format_player(player: PlayerInfo) -> str:
  captain = ", captain" if player.is_captain else ""

  return f"#{player.shirt_number} {player.name} ({player.position}{captain})"

def format_video_detected_events(event_type: VideoEventType, events: list[EventInfo]) -> str:
  if not events:
    return f"No '{event_type}' events found in the video."

  return "\n".join([
    f"{len(events)} '{event_type}' event{'s' if len(events) > 1 else ''}, in video order:",
    *(f"{index}. start={event.start_timestamp:.1f} end={event.end_timestamp:.1f}" for index, event in enumerate(events, start=1)),
  ])

def _sorted_events(match_info: MatchInfo, event_class: type):
  events = [
    (team, event)
    for team in (match_info.home, match_info.away)
    for event in team.events
    if isinstance(event, event_class)
  ]

  # sorted() is stable, so events in the same minute keep their original order.
  return sorted(events, key=lambda team_event: _minute_sort_key(team_event[1].minutes))

def _minute_sort_key(minutes) -> tuple[int, int]:
  # Handles plain minutes (67) as well as stoppage time written as text ("45+2").
  base, _, extra = str(minutes).partition("+")

  try:
    return int(base), int(extra or 0)
  except ValueError:
    return 999, 0

def _format_minute(minutes) -> str:
  return f"{minutes}'"

def _format_numbered_events(title: str, events: list, format_event, empty_text: str) -> list[str]:
  if not events:
    return [f"{title}: {empty_text}"]

  return [f"{title}:", *(f"{index}. {format_event(team, event)}" for index, (team, event) in enumerate(events, start=1))]