"""Running: a person covering more than a walking distance per second."""

from __future__ import annotations

import math

from ..types import Track
from .base import Sense, Signal, View, register


def speed_in_heights(track: Track, t: float, span_s: float) -> float | None:
    """Net distance covered over the last ``span_s``, in the person's own heights per second.

    Measuring in body heights cancels distance from the camera: a far, small
    person and a near, large one walking at the same pace score the same. Net
    displacement, not path length, so a jittering box does not add up to speed.
    """
    height = track.box[3] - track.box[1]
    if height <= 0 or not track.path:
        return None
    newest = track.path[-1]
    oldest = newest
    for sample in reversed(track.path):
        if t - sample[0] > span_s:
            break
        oldest = sample
    elapsed = newest[0] - oldest[0]
    if elapsed < 0.6 * span_s:
        return None
    return math.hypot(newest[1] - oldest[1], newest[2] - oldest[2]) / elapsed / height


@register
class Running(Sense):
    name = "running"
    watches_for = "a person moving at running speed"
    phrases = ("runs", "is running", "sprints", "rushes", "flees")
    example = ("Tell me if anyone runs through here.", "Is a person running?")
    objects = ("person",)
    verifier_note = (
        "The tracker measured this person moving faster than a walk, in body heights "
        "per second. Treat the speed as settled. Reject only if the outline is not a "
        "person on foot, or the order asks for something else that is not there."
    )

    SPEED = 1.6  # body heights per second; a brisk walk is about 0.9
    SPAN_S = 0.8  # measured over this long
    HOLD_S = 0.6  # and kept up for this long

    def __init__(self) -> None:
        self._fast_since: dict[int, tuple[float, float]] = {}  # started, last seen fast

    def update(self, view: View) -> list[Signal]:
        signals: list[Signal] = []
        for track in view.tracks:
            if track.label != "person":
                continue
            speed = speed_in_heights(track, view.t, self.SPAN_S)
            if speed is None or speed < self.SPEED:
                self._fast_since.pop(track.id, None)
                continue
            started, _ = self._fast_since.get(track.id, (view.t, view.t))
            self._fast_since[track.id] = (started, view.t)
            if view.t - started >= self.HOLD_S:
                detail = f"person moving at {speed:.1f} body heights per second"
                signals.append(Signal(self.name, view.t, detail, (track.box,), (track.id,)))
        for track_id in [k for k, v in self._fast_since.items() if view.t - v[1] > 5.0]:
            del self._fast_since[track_id]
        return signals
