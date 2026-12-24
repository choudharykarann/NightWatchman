"""The typed rule an English order is compiled into."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from ..detect import COCO_CLASSES

Kind = Literal["presence", "unattended", "patrol"]
BAG_CLASSES = ["backpack", "handbag", "suitcase"]


class Hours(BaseModel):
    """A daily window. ``start`` later than ``end`` means it wraps past midnight."""

    start: dt.time
    end: dt.time

    def contains(self, moment: dt.time) -> bool:
        if self.start <= self.end:
            return self.start <= moment < self.end
        return moment >= self.start or moment < self.end


class Rule(BaseModel):
    """One standing order, in the form the watch loop can execute.

    ``presence``    at least ``min_count`` of ``objects`` stay in ``zone`` for ``min_seconds``
    ``unattended``  a bag sits still with nobody near it for ``min_seconds``
    ``patrol``      nothing to detect; the vision model looks every ``patrol_every_s``

    The detector only knows *what class* something is. Anything about how it
    looks or what it is doing lives in ``question``, which the vision model
    answers from the frames before an alert is sent.
    """

    id: str
    text: str
    kind: Kind
    objects: list[str] = Field(default_factory=list)
    zone: str | None = None
    hours: Hours | None = None
    min_seconds: float = Field(default=1.0, ge=0.0, le=86_400.0)
    min_count: int = Field(default=1, ge=1, le=100)
    question: str
    cooldown_s: float = Field(default=30.0, ge=0.0)
    patrol_every_s: float = Field(default=10.0, ge=1.0)

    @field_validator("objects")
    @classmethod
    def _known_classes(cls, value: list[str]) -> list[str]:
        unknown = [v for v in value if v not in COCO_CLASSES]
        if unknown:
            raise ValueError(f"not detector classes: {unknown}")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def _kind_needs_objects(self) -> Rule:
        if self.kind == "unattended" and not self.objects:
            self.objects = list(BAG_CLASSES)
        if self.kind == "presence" and not self.objects:
            raise ValueError("a presence rule needs at least one object class")
        if self.kind == "patrol":
            self.objects = []
        return self

    def active_at(self, moment: dt.time) -> bool:
        return self.hours is None or self.hours.contains(moment)


Zones = dict[str, list[tuple[float, float]]]
