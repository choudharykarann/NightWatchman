"""Fall: a person's outline goes from upright to lying down, fast, and stays down."""

from __future__ import annotations

from collections import deque

from ..geometry import Box
from ..types import Track
from .base import Sense, Signal, View, register


@register
class Fall(Sense):
    name = "fall"
    watches_for = (
        "a person who goes from upright to lying down within a couple of seconds and stays down"
    )
    phrases = ("falls", "has fallen", "collapses", "is lying on the ground")
    example = (
        "Tell me if someone falls down.",
        "Is a person lying or collapsed on the ground?",
    )
    objects = ("person",)
    verifier_note = (
        "A posture sensor saw this person's outline go from upright to lying down in "
        "under three seconds. It cannot tell a fall from someone who lay down on "
        "purpose, and sitting, kneeling or bending over is not a fall."
    )

    UPRIGHT = 1.5  # box height / width at or above this is standing
    DOWN = 0.9  # at or below this is lying
    RECOVERED = 1.2  # above this the person is getting up again
    WINDOW_S = 2.5  # upright to down must take no longer than this
    FALL_S = 1.5  # and within this long ...
    DROP = 0.35  # ... the head must come down by this share of the standing height
    HOLD_S = 1.0  # stay down this long before saying anything
    GIVE_UP_S = 120.0  # stop repeating after this
    EDGE = 0.02  # outlines touching the frame edge are cut off, not lying down

    def __init__(self) -> None:
        self._stood: dict[int, tuple[float, Box]] = {}  # last time upright, and that box
        self._fell: dict[int, tuple[float, float]] = {}  # time of the fall, seconds it took
        self._seen: dict[int, float] = {}
        self._heads: dict[int, deque[tuple[float, float]]] = {}  # (time, top of the box)

    def update(self, view: View) -> list[Signal]:
        w, h = view.size
        people = [tr for tr in view.tracks if tr.label == "person"]
        visible = {tr.id for tr in people}
        signals: list[Signal] = []
        for track in people:
            x1, y1, x2, y2 = track.box
            if x2 <= x1 or y2 <= y1:
                continue
            self._seen[track.id] = view.t
            heads = self._heads.setdefault(track.id, deque())
            heads.append((view.t, y1))
            while view.t - heads[0][0] > self.FALL_S:
                heads.popleft()
            shape = (y2 - y1) / (x2 - x1)
            # Someone walking out of the bottom of the picture also gets shorter
            # and wider. A box on the border says nothing about posture.
            cut_off = (
                x1 < self.EDGE * w
                or y1 < self.EDGE * h
                or x2 > (1 - self.EDGE) * w
                or y2 > (1 - self.EDGE) * h
            )
            if shape >= self.UPRIGHT and not cut_off:
                self._stood[track.id] = (view.t, track.box)
                self._fell.pop(track.id, None)
                continue
            if track.id in self._fell:
                if shape > self.RECOVERED:
                    del self._fell[track.id]
            elif shape <= self.DOWN and not cut_off:
                stood = self._stood.get(track.id) or self._adopt(track, visible, view.t)
                if stood is not None and view.t - stood[0] <= self.WINDOW_S:
                    # Lying down slowly passes through the same shapes. What
                    # makes it a fall is how far the head came down in a moment.
                    head_before = heads[0][1]
                    if (
                        view.t - heads[0][0] < 0.5 * self.FALL_S
                        and view.t - stood[0] <= self.FALL_S
                    ):
                        head_before = stood[1][1]  # a track too new to have its own history
                    if y1 - head_before >= self.DROP * (stood[1][3] - stood[1][1]):
                        self._fell[track.id] = (view.t, view.t - stood[0])

            fell = self._fell.get(track.id)
            if fell is not None and self.HOLD_S <= view.t - fell[0] <= self.GIVE_UP_S:
                detail = (
                    f"person went from upright to lying down in {fell[1]:.1f}s "
                    f"and has been down for {view.t - fell[0]:.0f}s"
                )
                signals.append(Signal(self.name, view.t, detail, (track.box,), (track.id,)))
        self._forget(view.t)
        return signals

    def _adopt(self, track: Track, visible: set[int], t: float) -> tuple[float, Box] | None:
        """Find the standing person this lying one was a moment ago.

        A tall box and a wide box barely overlap, so the tracker often gives a
        falling person a new id half way down. If someone stood within a body
        height of here and their track has just ended, this is them.
        """
        x1, y1, x2, y2 = track.box
        for old_id, (stood_t, box) in list(self._stood.items()):
            if old_id in visible or t - stood_t > self.WINDOW_S:
                continue
            height = box[3] - box[1]
            foot_x, foot_y = (box[0] + box[2]) / 2, box[3]
            near_x = x1 - height <= foot_x <= x2 + height
            near_y = y1 - 0.5 * height <= foot_y <= y2 + 0.5 * height
            if near_x and near_y:
                del self._stood[old_id]
                self._stood[track.id] = (stood_t, box)
                return stood_t, box
        return None

    def _forget(self, t: float) -> None:
        for track_id in [k for k, seen in self._seen.items() if t - seen > 10.0]:
            del self._seen[track_id]
            self._fell.pop(track_id, None)
            self._heads.pop(track_id, None)
        for track_id in [k for k, (at, _) in self._stood.items() if t - at > 10.0]:
            del self._stood[track_id]
