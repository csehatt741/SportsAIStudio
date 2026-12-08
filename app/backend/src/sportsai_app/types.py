from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

class PlayerInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  id: int = Field(..., alias="i")
  name: str = Field(..., alias="n")

class TeamInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  cls: int = Field(..., alias="c")
  name: str = Field(..., alias="n")
  squad: dict[int, PlayerInfo] = Field(..., alias="s")

class MatchInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  home: TeamInfo = Field(..., alias="h")
  away: TeamInfo = Field(..., alias="a")

class HeaderInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  version: str = Field("1.0", alias="v")
  match: MatchInfo = Field(..., alias="m")

class Detection(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  id: int = Field(..., alias="i")
  type_cls: int | None = Field(None, alias="tc")
  type_conf: float | None = Field(None, alias="tcf")
  team_cls: int | None = Field(None, alias="tmc")
  team_conf: float | None = Field(None, alias="tmcf")
  player_jersey_num: int | None = Field(None, alias="pjn")
  player_jersey_conf: float | None = Field(None, alias="pjncf")
  player_id: int | None = Field(None, alias="pi")
  player_name: str | None = Field(None, alias="pn")
  bbox: list[int, int, int, int] = Field(..., alias="b")

class FrameInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  id: int = Field(..., alias="i")
  timestamp: float = Field(..., alias="t")
  is_new_scene: bool | None = Field(None, alias="ns", exclude_if=lambda v: v is False)
  scene_cls: int | None = Field(None, alias="sc")
  scene_conf: float | None = Field(None, alias="scf")
  scene_cut_cls: int | None = Field(None, alias="scc")
  scene_cut_conf: float | None = Field(None, alias="sccf")
  replay_cls: int | None = Field(None, alias="rc")
  replay_conf: float | None = Field(None, alias="rcf")
  scoring_cls: int | None = Field(None, alias="esc")
  scoring_conf: float | None = Field(None, alias="escf")
  detections: list[Detection] = Field(..., alias="d")

  @field_serializer("is_new_scene")
  def serialize_is_new_scene(self, value):
    return int(value) if value is not None else None

  @field_validator("is_new_scene", mode="before")
  @classmethod
  def deserialize_is_new_scene(cls, value):
    return bool(value) if value is not None else None

class FramesPageInfo(BaseModel):
  model_config = ConfigDict(validate_by_name=True)

  frames: list[FrameInfo] = Field(..., alias="f")
  next_cursor: str | None = Field(None, alias="n")
