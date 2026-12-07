import asyncio

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx

from sportsai_core.shared_types import PremierLeagueTeamClass

class EventType(StrEnum):
  GOAL = "goal"
  YELLOW_CARD = "yellow_card"
  RED_CARD = "red_card"
  SUBSTITUTION = "substitution"

@dataclass
class PlayerInfo:
  id: int
  name: str
  shirt_number: int
  position: str
  is_captain: bool

@dataclass
class PlayerDetails:
  name: str
  team_name: str
  jersey_number: int
  country: str
  picture_url: str
  position: str
  height: int
  weight: int

@dataclass
class EventInfo:
  type: EventType
  minutes: int

@dataclass
class GoalInfo(EventInfo):
  player: PlayerInfo

@dataclass
class CardInfo(EventInfo):
  player: PlayerInfo

@dataclass
class SubstitutionInfo(EventInfo):
  player_on: PlayerInfo
  player_off: PlayerInfo

@dataclass
class TeamInfo:
  cls: PremierLeagueTeamClass
  name: str
  abbr_name: str
  players: list[PlayerInfo]
  formation: str
  score: int
  events: list[EventInfo]

@dataclass
class MatchInfo:
  home: TeamInfo
  away: TeamInfo
  stadium_name: str
  duration_minutes: int

class MatchDataProvider:
  BASE_SPD_URL = "https://sdp-prem-prod.premier-league-prod.pulselive.com/api"
  BASE_RESOURCES_URL = "https://resources.premierleague.com"
  PREMIER_LEAGUE_ID = 8
  CARD_TYPE_YELLOW = "Yellow"
  CARD_TYPE_RED = "Red"

  async def get_match_info(self, season: int, home_team_name: str, away_team_name: str):
    async with self._create_client() as client:
      home_team_data, away_team_data = await self._get_team_data(client, season, home_team_name, away_team_name)

      match_data = await self._get_match_data(client, season, home_team_data["id"], away_team_data["id"])
      (home_team_lineup_data, away_team_lineup_data), (home_team_events_data, away_team_events_data) = await asyncio.gather(
        self._get_match_lineups_data(client, match_data["matchId"]),
        self._get_match_events_data(client, match_data["matchId"]),
      )

    home_team_players = self._create_team_player_infos(home_team_lineup_data)
    away_team_players = self._create_team_player_infos(away_team_lineup_data)

    home_team_info = self._create_team_info(
      team_name=home_team_name,
      match_team_data=match_data["homeTeam"],
      formation=home_team_lineup_data["formation"]["formation"],
      team_players=home_team_players,
      opponent_team_players=away_team_players,
      events_data=home_team_events_data)
    away_team_info = self._create_team_info(
      team_name=away_team_name,
      match_team_data=match_data["awayTeam"],
      formation=away_team_lineup_data["formation"]["formation"],
      team_players=away_team_players,
      opponent_team_players=home_team_players,
      events_data=away_team_events_data)

    return MatchInfo(home=home_team_info, away=away_team_info, stadium_name=match_data["ground"], duration_minutes=match_data["clock"])

  async def get_player_details(self, season: int, player_id: int):
    async with self._create_client() as client:
      response = await client.get(f"/v1/competitions/{self.PREMIER_LEAGUE_ID}/seasons/{season}/playerinfo/{player_id}")

    response_json = response.json()

    player_info = PlayerDetails(
      name=response_json["name"]["display"],
      team_name=response_json["currentTeam"]["name"],
      jersey_number=int(response_json["shirtNum"]),
      country=response_json["country"]["country"],
      picture_url=f"{self.BASE_RESOURCES_URL}/premierleague25/photos/players/40x40/{player_id}.png",
      position=response_json["position"],
      height=response_json["height"],
      weight=response_json["weight"]
    )
    
    return player_info

  def _create_client(self):
    return httpx.AsyncClient(base_url=self.BASE_SPD_URL)

  def _create_team_player_infos(self, lineup_data: Any):
    team_players = {
      player_data["id"]: PlayerInfo(
        id=player_data["id"],
        name=f"{player_data["firstName"]} {player_data["lastName"]}",
        shirt_number=int(player_data["shirtNum"]),
        position=player_data["position"],
        is_captain=bool(player_data["isCaptain"])
      )
      for player_data in lineup_data["players"]
    }

    return team_players

  def _create_team_info(self, team_name: str, match_team_data: Any, formation: str, team_players: Any, opponent_team_players: Any, events_data: Any):
    players = team_players | opponent_team_players

    team_goal_events = [
      GoalInfo(type=EventType.GOAL, minutes=event_data["time"], player=players[event_data["playerId"]])
      for event_data in events_data["goals"]
    ]
    team_card_events = [
      CardInfo(
        type=EventType.YELLOW_CARD if event_data["type"] == self.CARD_TYPE_YELLOW else EventType.RED_CARD,
        minutes=event_data["time"],
        player=team_players[event_data["playerId"]]
      )
      for event_data in events_data["cards"]
    ]
    team_subs_events = [
      SubstitutionInfo(
        type=EventType.SUBSTITUTION,
        minutes=event_data["time"],
        player_on=team_players[event_data["playerOnId"]],
        player_off=team_players[event_data["playerOffId"]]
      )
      for event_data in events_data["subs"]
    ]
    team_events = team_goal_events + team_card_events + team_subs_events

    team_info = TeamInfo(
      cls=PremierLeagueTeamClass(team_name),
      name=match_team_data["name"],
      abbr_name=match_team_data["abbr"],
      players=list(team_players.values()),
      formation=formation,
      score=match_team_data["score"],
      events=team_events
    )

    return team_info

  async def _get_team_data(self, client: httpx.AsyncClient, season: int, home_team_name: str, away_team_name: str):
    response = await client.get(
      f"/v1/competitions/{self.PREMIER_LEAGUE_ID}/seasons/{season}/teams",
      params={
        "_limit": 20,
      },
    )

    response_json = response.json()

    home_team_data = None
    away_team_data = None

    for team_data in response_json["data"]:
      name = team_data["name"].replace(" ", "_").lower()
      short_name = team_data["shortName"].replace(" ", "_").lower()

      team_names = [name, short_name]

      if home_team_name in team_names:
        home_team_data = team_data

      if away_team_name in team_names:
        away_team_data = team_data

    return home_team_data, away_team_data

  async def _get_match_data(self, client: httpx.AsyncClient, season: int, home_team_id: int, away_team_id: int):
    next_page_cursor: str = None
    current_match_data: Any = None

    while current_match_data is None:
      params = {
        "competition": self.PREMIER_LEAGUE_ID,
        "season": season,
        "_limit": 100,
      }

      if next_page_cursor is not None:
        params["_next"] = next_page_cursor

      response = await client.get("/v2/matches", params=params)
      
      response_json = response.json()

      for match_data in response_json["data"]:
        if (
          match_data["homeTeam"]["id"] == home_team_id and
          match_data["awayTeam"]["id"] == away_team_id
        ):
          current_match_data = match_data
          break

      next_page_cursor = response_json["pagination"]["_next"]

    return current_match_data

  async def _get_match_lineups_data(self, client: httpx.AsyncClient, match_id: int):
    response = await client.get(f"/v3/matches/{match_id}/lineups")
    
    response_json = response.json()

    home_team_lineup_data = response_json["home_team"]
    away_team_lineup_data = response_json["away_team"]

    return home_team_lineup_data, away_team_lineup_data

  async def _get_match_events_data(self, client: httpx.AsyncClient, match_id: int):
    response = await client.get(f"/v1/matches/{match_id}/events")
    
    response_json = response.json()

    home_team_events_data = response_json["homeTeam"]
    away_team_events_data = response_json["awayTeam"]

    return home_team_events_data, away_team_events_data