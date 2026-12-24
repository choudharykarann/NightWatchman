"""Rule engine: turns tracks into candidate alarms ("triggers").

This stage is pure geometry and timers. It is deliberately generous: its job
is to never miss, and to hand anything plausible to the vision model, whose
job is to say no. All state is keyed by rule and track, and all timing comes
from the caller, so the engine is deterministic and unit-testable without video.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from .geometry import Box, expand, intersects, point_in_polygon, segments_cross
from .orders.schema import Rule, Zones
from .senses import Signal
from .types import Track


@dataclass(frozen=True)
class Trigger:
    rule: Rule
    t: float
    track_ids: tuple[int, ...]
    boxes: tuple[Box, ...]
    summary: str  # what the detector saw, in words, for the vision model and the log


class RuleEngine:
    GRACE_S = 1.0  # a track may flicker out of its condition this long without resetting
    RETRIGGER_S = 3.0  # minimum gap between two triggers of the same rule
    REVERIFY_S = 20.0  # a track that keeps meeting the condition is re-checked this often
    CROSSING_HOLD_S = 10.0  # a crossing seen while the rule could not fire waits this long

    def __init__(self, rules: list[Rule], zones: Zones) -> None:
        self.rules = rules
        self.zones = zones
        # (rule id, track id) -> (condition first met, condition last met)
        self._since: dict[tuple[str, int], tuple[float, float]] = {}
        # (rule id, track id) -> (still since, anchor x, anchor y, last seen)
        self._still: dict[tuple[str, int], tuple[float, float, float, float]] = {}
        self._fired: dict[tuple[str, int], float] = {}
        self._reported: set[tuple[str, int]] = set()  # already alerted on: never repeat
        self._last_trigger: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._patrol_last: dict[str, float] = {}
        self._patrol_motion: dict[str, bool] = {}
        # (rule id, track id) -> (anchor x, anchor y, time) at the previous frame
        self._anchor: dict[tuple[str, int], tuple[float, float, float]] = {}
        # (rule id, track id) -> (time, heading) of a crossing not yet reported
        self._crossed: dict[tuple[str, int], tuple[float, str]] = {}
        self._signals: list[Signal] = []  # what the senses reported for the current frame

    def confirm(self, rule_id: str, t: float, track_ids: tuple[int, ...] = ()) -> None:
        """Tell the engine an alert was sent, starting that rule's cooldown.

        Cooldown starts on a *confirmed* alert, not on a trigger: a rejected
        trigger must not silence the rule for the real intruder seconds later.
        The tracks that were alerted on are never alerted on again by this rule.
        """
        rule = next((r for r in self.rules if r.id == rule_id), None)
        if rule is not None:
            self._cooldown_until[rule_id] = t + rule.cooldown_s
            self._reported.update((rule_id, tid) for tid in track_ids)

    def step(
        self,
        tracks: list[Track],
        t: float,
        when: dt.datetime,
        frame_size: tuple[int, int],
        motion: bool = True,
        signals: list[Signal] | None = None,
    ) -> list[Trigger]:
        self._signals = signals or []
        triggers: list[Trigger] = []
        for rule in self.rules:
            if not rule.active_at(when.time()):
                continue
            cooling = t < self._cooldown_until.get(rule.id, 0.0)
            if rule.kind == "patrol":
                trigger = None if cooling else self._patrol(rule, t, motion)
            elif cooling or t - self._last_trigger.get(rule.id, -1e9) < self.RETRIGGER_S:
                # Not allowed to fire right now, but dwell clocks keep running so
                # someone who arrived during the pause is not given a fresh start.
                self._advance_timers(rule, tracks, t, frame_size)
                trigger = None
            elif rule.kind == "presence":
                trigger = self._presence(rule, tracks, t, frame_size)
            elif rule.kind == "crossing":
                trigger = self._crossing(rule, tracks, t, frame_size)
            elif rule.kind == "sense":
                trigger = self._sense(rule, t, frame_size)
            else:
                trigger = self._unattended(rule, tracks, t, frame_size)
            if trigger is not None:
                self._last_trigger[rule.id] = t
                triggers.append(trigger)
        self._forget_stale(t)
        return triggers

    # -- helpers -------------------------------------------------------------

    def _in_zone(self, rule: Rule, track: Track, frame_size: tuple[int, int]) -> bool:
        if rule.zone is None or rule.zone not in self.zones:
            return True
        w, h = frame_size
        x, y = track.anchor
        return point_in_polygon((x / w, y / h), self.zones[rule.zone])

    def _dwell(self, rule: Rule, track: Track, t: float) -> float:
        """Update and return how long this track has continuously met the rule."""
        return self._dwell_id(rule, track.id, t)

    def _dwell_id(self, rule: Rule, subject: int, t: float) -> float:
        key = (rule.id, subject)
        start, last = self._since.get(key, (t, t))
        if t - last > self.GRACE_S:
            start = t
        self._since[key] = (start, t)
        return t - start

    def _eligible(self, rule: Rule, track: Track, t: float) -> bool:
        return self._eligible_id(rule, track.id, t)

    def _eligible_id(self, rule: Rule, subject: int, t: float) -> bool:
        key = (rule.id, subject)
        if key in self._reported:
            return False
        fired_at = self._fired.get(key)
        return fired_at is None or t - fired_at >= self.REVERIFY_S

    def _advance_timers(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> None:
        """Keep dwell timers running while a rule is briefly not allowed to fire."""
        if rule.kind == "presence":
            for track in tracks:
                if track.label in rule.objects and self._in_zone(rule, track, frame_size):
                    self._dwell(rule, track, t)
        elif rule.kind == "unattended":
            self._still_times(rule, tracks, t, frame_size)
        elif rule.kind == "crossing":
            self._note_crossings(rule, tracks, t, frame_size)
        elif rule.kind == "sense":
            self._held_signals(rule, t, frame_size)

    def _held_signals(
        self, rule: Rule, t: float, frame_size: tuple[int, int]
    ) -> list[tuple[Signal, tuple[int, ...], float]]:
        """This rule's signals in its zone, with their subjects and how long each has held.

        A subject is a track id, or for something untracked (a flame) a negative
        number made from the part of the frame it is in. Either way it gets the
        same dwell clock and the same "already checked" memory as a track.
        """
        w, h = frame_size
        out: list[tuple[Signal, tuple[int, ...], float]] = []
        for signal in self._signals:
            if signal.sense != rule.sense or not signal.boxes:
                continue
            if rule.zone is not None and rule.zone in self.zones:
                x1, _, x2, y2 = signal.boxes[0]
                if not point_in_polygon(((x1 + x2) / 2 / w, y2 / h), self.zones[rule.zone]):
                    continue
            subjects = signal.track_ids or (-1 - signal.region,)
            held = max(self._dwell_id(rule, subject, t) for subject in subjects)
            out.append((signal, subjects, held))
        return out

    def _sense(self, rule: Rule, t: float, frame_size: tuple[int, int]) -> Trigger | None:
        for signal, subjects, held in self._held_signals(rule, t, frame_size):
            if held < rule.min_seconds:
                continue
            if not any(self._eligible_id(rule, subject, t) for subject in subjects):
                continue
            for subject in subjects:
                self._fired[(rule.id, subject)] = t
            where = f" in zone '{rule.zone}'" if rule.zone else ""
            summary = f"{rule.sense} sensor{where}: {signal.detail}"
            return Trigger(rule, t, subjects, signal.boxes, summary)
        return None

    def _presence(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> Trigger | None:
        ready: list[Track] = []
        for track in tracks:
            if track.label not in rule.objects or not self._in_zone(rule, track, frame_size):
                continue
            if self._dwell(rule, track, t) >= rule.min_seconds:
                ready.append(track)
        if len(ready) < rule.min_count or not any(self._eligible(rule, tr, t) for tr in ready):
            return None
        for track in ready:
            self._fired[(rule.id, track.id)] = t

        names = sorted({tr.label for tr in ready})
        what = f"{len(ready)} x {'/'.join(names)}" if len(ready) > 1 else names[0]
        where = f" in zone '{rule.zone}'" if rule.zone else ""
        longest = max(t - self._since[(rule.id, tr.id)][0] for tr in ready)
        summary = f"{what}{where} for {longest:.0f}s"
        return Trigger(
            rule, t, tuple(tr.id for tr in ready), tuple(tr.box for tr in ready), summary
        )

    def _still_times(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> list[tuple[Track, float]]:
        """For each bag in the rule, how long it has sat still with nobody near."""
        people = [tr for tr in tracks if tr.label == "person"]
        out: list[tuple[Track, float]] = []
        for track in tracks:
            if track.label not in rule.objects or not self._in_zone(rule, track, frame_size):
                continue
            key = (rule.id, track.id)
            cx, cy = track.center
            since, ax, ay, _ = self._still.get(key, (t, cx, cy, t))
            tolerance = 0.5 * max(track.box[2] - track.box[0], track.box[3] - track.box[1])
            moved = abs(cx - ax) > tolerance or abs(cy - ay) > tolerance
            attended = any(intersects(expand(p.box, 1.6, 1.15), track.box) for p in people)
            if moved or attended:
                since, ax, ay = t, cx, cy
            self._still[key] = (since, ax, ay, t)
            out.append((track, t - since))
        return out

    def _unattended(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> Trigger | None:
        ready = [
            track
            for track, still_for in self._still_times(rule, tracks, t, frame_size)
            if still_for >= rule.min_seconds and self._eligible(rule, track, t)
        ]
        if not ready:
            return None
        for track in ready:
            self._fired[(rule.id, track.id)] = t
        track = ready[0]
        still_for = t - self._still[(rule.id, track.id)][0]
        where = f" in zone '{rule.zone}'" if rule.zone else ""
        summary = f"{track.label}{where} left with nobody near it for {still_for:.0f}s"
        return Trigger(
            rule, t, tuple(tr.id for tr in ready), tuple(tr.box for tr in ready), summary
        )

    def _note_crossings(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> None:
        """Record every track whose path crossed the rule's line since the last frame."""
        assert rule.line is not None
        w, h = frame_size
        (ax, ay), (bx, by) = self.zones[rule.line]
        a, b = (ax * w, ay * h), (bx * w, by * h)
        for track in tracks:
            if track.label not in rule.objects:
                continue
            key = (rule.id, track.id)
            now = track.anchor
            before = self._anchor.get(key)
            self._anchor[key] = (now[0], now[1], t)
            if before is None or not segments_cross((before[0], before[1]), now, a, b):
                continue
            # Heading comes from the motion model when it has one: a single
            # frame-to-frame step is mostly detector jitter.
            vx, vy = track.velocity
            if abs(vx) + abs(vy) < 1.0:
                vx, vy = now[0] - before[0], now[1] - before[1]
            if abs(vx) >= abs(vy):
                heading = "right" if vx > 0 else "left"
            else:
                heading = "down" if vy > 0 else "up"
            if rule.direction in ("any", heading):
                self._crossed[key] = (t, heading)

    def _crossing(
        self, rule: Rule, tracks: list[Track], t: float, frame_size: tuple[int, int]
    ) -> Trigger | None:
        self._note_crossings(rule, tracks, t, frame_size)
        ready: list[tuple[Track, str]] = []
        for track in tracks:
            noted = self._crossed.get((rule.id, track.id))
            if noted is None or not self._eligible(rule, track, t):
                continue
            if t - noted[0] <= self.CROSSING_HOLD_S:
                ready.append((track, noted[1]))
        if not ready:
            return None
        for track, _ in ready:
            self._fired[(rule.id, track.id)] = t
            del self._crossed[(rule.id, track.id)]
        track, heading = ready[0]
        more = f" (+{len(ready) - 1} more)" if len(ready) > 1 else ""
        summary = f"{track.label} crossed line '{rule.line}' heading {heading}{more}"
        return Trigger(
            rule, t, tuple(tr.id for tr, _ in ready), tuple(tr.box for tr, _ in ready), summary
        )

    def _patrol(self, rule: Rule, t: float, motion: bool) -> Trigger | None:
        """Ask the vision model to look, but only if the scene changed since last time."""
        if motion:
            self._patrol_motion[rule.id] = True
        last = self._patrol_last.get(rule.id)
        due = last is None or t - last >= rule.patrol_every_s
        if not due or not self._patrol_motion.get(rule.id, False):
            return None
        self._patrol_last[rule.id] = t
        self._patrol_motion[rule.id] = False
        return Trigger(rule, t, (), (), "routine patrol check, no detector trigger")

    def _forget_stale(self, t: float) -> None:
        """Drop state for tracks that are long gone, so memory stays bounded."""
        horizon = max(60.0, self.REVERIFY_S * 2)
        for key in [k for k, (_, last) in self._since.items() if t - last > horizon]:
            del self._since[key]
        for key2 in [k for k, v in self._still.items() if t - v[3] > horizon]:
            del self._still[key2]
        for key3 in [k for k, fired in self._fired.items() if t - fired > horizon * 10]:
            del self._fired[key3]
        for key4 in [k for k, v in self._anchor.items() if t - v[2] > horizon]:
            del self._anchor[key4]
        for key5 in [k for k, v in self._crossed.items() if t - v[0] > self.CROSSING_HOLD_S]:
            del self._crossed[key5]
