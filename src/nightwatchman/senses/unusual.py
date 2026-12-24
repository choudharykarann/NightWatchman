"""Unusual: learn what is normal on this camera, and report what is not.

Every other order says what to look for. This one does not. It keeps a record
of what the things in front of this camera usually do (where they go, which
way, how fast, how long they stand still, at what hours) and asks one question
of everything it sees: *what share of the tracks seen before did this?*

That share is estimated with the rule of succession, ``(k + 1) / (n + 2)``:
after ``n`` earlier tracks of which ``k`` did the same thing, that is the chance
the next one would. Two consequences fall out of it for free:

* nothing can be called rarer than 1 in 100 until about a hundred tracks have
  been seen, so there is no separate warm-up period to tune;
* every reason is in the same unit, a share of past tracks, so "in a place
  nobody goes" and "faster than anyone before" can be compared directly.

A camera on a busy square sees *something* rare from most people, simply
because each of them is tested against many places. So before a track is
learned, the most surprising thing it did is scored against the habits as they
stood without it, and the alarm level is never lower than what 99% of earlier
tracks reached. On a camera where nothing changes, about one track in a
hundred is reported, whatever the scene looks like.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..types import Track
from .base import Sense, Signal, View, register
from .running import speed_in_heights

COLS, ROWS, BINS = 12, 8, 8  # the frame as a grid of places, and compass directions
HEADING_NAMES = ("right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right")
KEEP = 5000  # how many past tracks' speeds, stays and scores are remembered


def cell_of(x: float, y: float) -> int:
    col = min(COLS - 1, max(0, int(x * COLS)))
    row = min(ROWS - 1, max(0, int(y * ROWS)))
    return row * COLS + col


def around(cell: int) -> list[int]:
    """A cell and its neighbours: a habit is about an area, not one grid square."""
    row, col = divmod(cell, COLS)
    return [
        r * COLS + c
        for r in range(max(0, row - 1), min(ROWS, row + 2))
        for c in range(max(0, col - 1), min(COLS, col + 2))
    ]


def share(k: float, n: float) -> float:
    """Rule of succession: the chance the next track does what k of n did."""
    return (k + 1.0) / (n + 2.0)


@dataclass
class Visit:
    """What one track did while it was in view."""

    cells: set[int] = field(default_factory=set)
    moving: set[int] = field(default_factory=set)
    headings: set[tuple[int, int]] = field(default_factory=set)
    speeds: list[float] = field(default_factory=list)
    longest_still: float = 0.0
    peak: float = 0.0  # the most surprising thing it kept up, against the habits before it
    hour: int | None = None
    day: str | None = None


@dataclass
class Habits:
    """What one kind of object (people, vehicles, ...) usually does on one camera."""

    tracks: int = 0
    place: list[int] = field(default_factory=lambda: [0] * (COLS * ROWS))
    moving: list[int] = field(default_factory=lambda: [0] * (COLS * ROWS))
    heading: list[list[int]] = field(
        default_factory=lambda: [[0] * BINS for _ in range(COLS * ROWS)]
    )
    speeds: list[float] = field(default_factory=list)  # each track's usual top speed
    stays: list[float] = field(default_factory=list)  # each track's longest time standing still
    peaks: list[float] = field(default_factory=list)  # each track's surprise before it was learned
    hours: list[int] = field(default_factory=lambda: [0] * 24)
    days: list[str] = field(default_factory=list)

    def came_here(self, cell: int) -> float:
        return share(self.place[cell], self.tracks)

    def went_this_way(self, cell: int, heading: int) -> tuple[float, int, int]:
        """Share of the tracks that moved through here heading within 45 degrees of this."""
        n = self.moving[cell]
        k = min(n, sum(self.heading[cell][(heading + d) % BINS] for d in (-1, 0, 1)))
        return share(k, n), k, n

    def as_fast(self, speed: float) -> float:
        return share(sum(1 for s in self.speeds if s >= speed), len(self.speeds))

    def stayed_as_long(self, seconds: float) -> float:
        return share(sum(1 for s in self.stays if s >= seconds), len(self.stays))

    def at_this_hour(self, hour: int) -> float | None:
        """None until three different days have been seen: one night proves nothing."""
        if len(self.days) < 3:
            return None
        return share(self.hours[hour], self.tracks)

    def alarm_level(self, rarity: float, alpha: float) -> float:
        """Surprise (in nats) a track must keep up before it is reported."""
        level = math.log(rarity)
        if len(self.peaks) >= 20:
            ranked = sorted(self.peaks)
            level = max(level, ranked[min(len(ranked) - 1, int((1 - alpha) * len(ranked)))])
        return level

    def learn(self, visit: Visit) -> None:
        self.tracks += 1
        for cell in visit.cells:
            self.place[cell] += 1
        for cell in visit.moving:
            self.moving[cell] += 1
        for cell, heading in visit.headings:
            self.heading[cell][heading] += 1
        if visit.speeds:
            ranked = sorted(visit.speeds)
            self.speeds.append(ranked[int(0.9 * (len(ranked) - 1))])
        self.stays.append(visit.longest_still)
        self.peaks.append(visit.peak)
        for kept in (self.speeds, self.stays, self.peaks):
            del kept[:-KEEP]
        if visit.hour is not None and visit.day is not None:
            self.hours[visit.hour] += 1
            if visit.day not in self.days:
                self.days = [*self.days, visit.day][-400:]


@dataclass
class _Live:
    visit: Visit
    label: str
    group: str
    last_seen: float
    still_since: float
    still_at: tuple[float, float]
    recent: deque[tuple[float, float, str]] = field(default_factory=deque)


@register
class Unusual(Sense):
    name = "unusual"
    watches_for = (
        "anything this camera has rarely or never seen before: someone where nobody goes, "
        "moving the wrong way, far faster than usual, standing around far longer than "
        "usual, or there at an hour when nobody is. It learns what is normal by itself"
    )
    phrases = ("anything unusual", "out of the ordinary", "something strange", "suspicious")
    example = (
        "Tell me about anything out of the ordinary.",
        "Is the outlined subject really there, and not a shadow or a reflection?",
    )
    # Things that move by themselves. A shelf of bowls has no habits worth learning.
    objects = ("person", "car", "truck", "bus", "motorcycle", "bicycle", "dog", "cat")
    verifier_note = (
        "A sensor that has learned this camera's habits found this rare here; its reason "
        "is given as what the detector saw. Treat the rarity as settled: you cannot see "
        "habits in a few frames. Reject only if the outlined subject is not really there."
    )

    RARITY = 100.0  # report what fewer than about 1 in this many earlier tracks did
    ALPHA = 0.01  # and never more than about this share of tracks on an unchanged scene
    HOLD_S = 1.5  # the surprise must last this long: one odd frame is noise
    GONE_S = 2.0  # a track unseen this long has left and is learned
    MOVING = 0.2  # body heights per second; slower than this is standing

    def __init__(self, rarity: float | None = None) -> None:
        self.rarity = rarity or self.RARITY
        self.habits: dict[str, Habits] = {}
        self._live: dict[int, _Live] = {}

    # -- the plug-in contract --------------------------------------------------

    def update(self, view: View) -> list[Signal]:
        w, h = view.size
        signals: list[Signal] = []
        for track in view.tracks:
            if track.label not in self.objects:
                continue
            x, y = track.anchor[0] / w, track.anchor[1] / h
            live = self._live.get(track.id)
            if live is None:
                live = self._live[track.id] = _Live(
                    Visit(), track.label, track.group, view.t, view.t, (x, y)
                )
                if view.when is not None:
                    live.visit.hour, live.visit.day = view.when.hour, view.when.date().isoformat()
            live.last_seen, live.label = view.t, track.label
            habits = self.habits.setdefault(live.group, Habits())
            score, reason = self._surprise(habits, live, track, x, y, view.t, h)

            live.recent.append((view.t, score, reason))
            while view.t - live.recent[0][0] > self.HOLD_S:
                live.recent.popleft()
            if view.t - live.recent[0][0] < 0.8 * self.HOLD_S:
                continue
            held = min(s for _, s, _ in live.recent)
            live.visit.peak = max(live.visit.peak, held)
            if held >= habits.alarm_level(self.rarity, self.ALPHA):
                signals.append(Signal(self.name, view.t, reason, (track.box,), (track.id,)))

        for track_id in [k for k, v in self._live.items() if view.t - v.last_seen > self.GONE_S]:
            self._learn(track_id)
        return signals

    def flush(self) -> None:
        """Learn every track still in view. Called when a watch ends."""
        for track_id in list(self._live):
            self._learn(track_id)

    def load(self, path: Path) -> None:
        if path.exists():
            saved = json.loads(path.read_text())
            self.habits = {group: Habits(**fields) for group, fields in saved["groups"].items()}

    def save(self, path: Path) -> None:
        self.flush()
        path.parent.mkdir(parents=True, exist_ok=True)
        groups = {group: asdict(habits) for group, habits in self.habits.items()}
        path.write_text(json.dumps({"version": 1, "groups": groups}))

    # -- internals -------------------------------------------------------------

    def _learn(self, track_id: int) -> None:
        live = self._live.pop(track_id)
        self.habits.setdefault(live.group, Habits()).learn(live.visit)

    def _surprise(
        self, habits: Habits, live: _Live, track: Track, x: float, y: float, t: float, h: int
    ) -> tuple[float, str]:
        """How rare what this track is doing right now is, and the rarest thing in words.

        Also notes what it is doing, so that it can be learned when it leaves.
        """
        visit, what, n = live.visit, live.label, habits.tracks
        cell = cell_of(x, y)
        visit.cells.update(around(cell))
        found = [
            (habits.came_here(cell), f"{what} where {habits.place[cell]} of {n} seen before came")
        ]

        speed = speed_in_heights(track, t, 0.8)
        if speed is not None and speed >= self.MOVING:
            visit.speeds.append(speed)
            visit.moving.update(around(cell))
            found.append(
                (
                    habits.as_fast(speed),
                    f"{what} moving at {speed:.1f} body heights per second, faster than "
                    f"all but {sum(1 for s in habits.speeds if s >= speed)} of {n} seen before",
                )
            )
            vx, vy = track.velocity
            if abs(vx) + abs(vy) >= 1.0:
                heading = round(math.atan2(vy, vx) / (2 * math.pi / BINS)) % BINS
                visit.headings.update((c, heading) for c in around(cell))
                way, k, through = habits.went_this_way(cell, heading)
                found.append(
                    (
                        way,
                        f"{what} heading {HEADING_NAMES[heading]} where {k} of {through} "
                        "that moved through here went that way",
                    )
                )

        tolerance = 0.5 * (track.box[3] - track.box[1]) / h
        if abs(x - live.still_at[0]) > tolerance or abs(y - live.still_at[1]) > tolerance:
            live.still_since, live.still_at = t, (x, y)
        still = t - live.still_since
        visit.longest_still = max(visit.longest_still, still)
        if still >= 5.0:
            found.append(
                (
                    habits.stayed_as_long(still),
                    f"{what} in one spot for {still:.0f}s, longer than all but "
                    f"{sum(1 for s in habits.stays if s >= still)} of {n} seen before",
                )
            )

        if visit.hour is not None:
            usual = habits.at_this_hour(visit.hour)
            if usual is not None:
                found.append(
                    (
                        usual,
                        f"{what} at {visit.hour:02d}:00, an hour when "
                        f"{habits.hours[visit.hour]} of {n} seen before were here",
                    )
                )

        rarest, reason = min(found)
        return -math.log(rarest), reason
