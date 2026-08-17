"""Pydantic contracts shared by the compiler, reducer, service, and UI."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

Subject = Literal["joke"]
ObjectType = Literal[
    "text_card",
    "equation_stack",
    "answer_box",
    "number_line",
    "geometry_figure",
    "process_flow",
    "comparison_table",
    "scene_asset",
]
Zone = Literal["main", "visual", "summary"]


class WhiteboardObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")
    object_type_id: ObjectType
    zone_id: Zone = "main"
    order: int = Field(default=50, ge=0, le=99)
    props: Dict[str, Any] = Field(default_factory=dict)
    pinned: bool = False


class ClearCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["clear"]


class UpsertCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["upsert"]
    object: WhiteboardObject


class RemoveCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["remove"]
    instance_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")


class FocusCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["focus"]
    instance_ids: List[str] = Field(min_length=1, max_length=6)

    @field_validator("instance_ids")
    @classmethod
    def validate_ids(cls, values: List[str]) -> List[str]:
        import re

        pattern = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
        if any(not pattern.fullmatch(value) for value in values):
            raise ValueError("focus contains an invalid instance id")
        return values


WhiteboardCommand = Annotated[
    Union[ClearCommand, UpsertCommand, RemoveCommand, FocusCommand],
    Field(discriminator="op"),
]


class WhiteboardPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    commands: List[WhiteboardCommand] = Field(default_factory=list, max_length=4)


class WhiteboardState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    revision: int = Field(default=0, ge=0)
    objects: Dict[str, WhiteboardObject] = Field(default_factory=dict)
    focused_ids: List[str] = Field(default_factory=list)


class TutorTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: Subject
    message: str
    current_node: str = "UNKNOWN"
    whiteboard_patch: WhiteboardPatch = Field(default_factory=WhiteboardPatch)
    whiteboard_state: WhiteboardState = Field(default_factory=WhiteboardState)
    metadata: Dict[str, Any] = Field(default_factory=dict)
