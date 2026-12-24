"""The plug-in contract for senses.

The detector knows eighty classes of *thing*. A sense knows one kind of
*event*: a fall, a scuffle, a flame. Each is a small, cheap piece of signal
processing over what the cascade already has (tracks and pixels), and each is
deliberately generous, because its only job is to decide when the vision model
should look.

A sense is one class. Registering it is all it takes for the rest of the system
to know about it:

* the orders compiler lists it in its prompt and offers its name in the JSON
  schema, so "tell me if someone falls" compiles to it with no other change;
* the watch loop runs it only while some order uses it;
* the verifier is told what the sense measured and what it tends to mistake.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import ClassVar

from ..geometry import Box
from ..types import Frame, Track

ENTRY_POINT_GROUP = "nightwatchman.senses"


@dataclass(frozen=True)
class View:
    """What a sense is shown for one frame."""

    frame: Frame
    tracks: Sequence[Track]
    t: float
    when: dt.datetime | None = None  # wall-clock time, when the caller knows it

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.frame.shape[:2]
        return w, h


@dataclass(frozen=True)
class Signal:
    """A sense saying "this is happening now". Sent every frame while it holds."""

    sense: str
    t: float
    detail: str  # what was measured, in words, for the vision model and the log
    boxes: tuple[Box, ...]
    track_ids: tuple[int, ...] = ()
    region: int = 0  # identity of a subject that has no track, e.g. a cell of the frame


class Sense:
    """Base class. Subclass it, fill in the class attributes, implement ``update``."""

    name: ClassVar[str]  # what orders are compiled to; lower-case, one word
    watches_for: ClassVar[str]  # one line the compiler reads to decide when to use it
    phrases: ClassVar[tuple[str, ...]]  # how an owner would say it
    example: ClassVar[tuple[str, str]]  # (an order, the yes/no question it becomes)
    objects: ClassVar[tuple[str, ...]] = ()  # detector classes it looks at, if any
    # Told to the vision model with each trigger: what was measured, what it gets wrong.
    verifier_note: ClassVar[str]

    def update(self, view: View) -> list[Signal]:
        raise NotImplementedError

    # A sense may keep what it has learned between runs. Most have nothing to keep.
    def load(self, path: Path) -> None:
        """Restore what was learned on this camera before, if anything."""

    def save(self, path: Path) -> None:
        """Keep what has been learned on this camera."""


_REGISTRY: dict[str, type[Sense]] = {}
_REQUIRED = ("name", "watches_for", "phrases", "example", "verifier_note")


def register(cls: type[Sense]) -> type[Sense]:
    """Class decorator: make a sense known to the compiler, the loop and the verifier."""
    missing = [attr for attr in _REQUIRED if not hasattr(cls, attr)]
    if missing:
        raise TypeError(f"{cls.__name__} is missing {', '.join(missing)}")
    if not re.fullmatch(r"[a-z][a-z_]{1,23}", cls.name):
        raise ValueError(f"sense name {cls.name!r} must be a short lower-case word")
    if _REGISTRY.get(cls.name, cls) is not cls:
        raise ValueError(f"a sense named {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def load_plugins() -> list[str]:
    """Import senses that other installed packages expose, and return their names.

    A package adds a sense by declaring an entry point in the
    ``nightwatchman.senses`` group that points at its class. A plug-in that
    fails to import is skipped with its name reported, never fatal: a broken
    add-on must not stop the cameras being watched.
    """
    broken: list[str] = []
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        try:
            register(entry.load())
        except Exception:
            broken.append(entry.name)
    return broken


def available() -> dict[str, type[Sense]]:
    """Every registered sense, by name, in a stable order."""
    return dict(sorted(_REGISTRY.items()))


def get(name: str) -> type[Sense] | None:
    return _REGISTRY.get(name)


def make_senses(names: Sequence[str | None]) -> list[Sense]:
    """One fresh instance of each named sense. Unused senses cost nothing."""
    wanted = sorted({n for n in names if n})
    unknown = [n for n in wanted if n not in _REGISTRY]
    if unknown:
        raise ValueError(f"unknown sense: {', '.join(unknown)}")
    return [_REGISTRY[n]() for n in wanted]
