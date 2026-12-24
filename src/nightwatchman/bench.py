"""Measurements: how fast each stage is, and how well the tracker holds identity.

The tracking scenarios are synthetic on purpose: only there is the true
identity of every box known, so an identity switch can be counted instead of
guessed. The clip measurements use real detections but have no ground truth;
they report how many tracks the same detections were split into.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import Box, iou
from .motion import MotionGate
from .sources import Timed
from .track import Tracker
from .types import Detection, Frame

FPS = 8.0
# One scenario frame: the true (object id, box) pairs and what the detector reports.
Step = tuple[list[tuple[int, Box]], list[Detection]]


def _box(cx: float, cy: float, w: float = 40.0, h: float = 80.0) -> Box:
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _jitter(box: Box, rng: np.random.Generator, px: float = 1.5) -> Box:
    dx, dy = rng.normal(0, px, 2)
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def behind_a_pillar(seed: int = 0) -> list[Step]:
    """One person walks at a steady pace and is hidden for a second on the way."""
    rng = np.random.default_rng(seed)
    steps: list[Step] = []
    for i in range(48):
        truth = _box(60 + 6.0 * i, 200)
        hidden = 18 <= i < 26
        dets = [] if hidden else [Detection(_jitter(truth, rng), 0.9, "person")]
        steps.append(([] if hidden else [(1, truth)], dets))
    return steps


def crossing_paths(seed: int = 0) -> list[Step]:
    """Two people walk towards each other and pass; while they overlap the detector sees one."""
    rng = np.random.default_rng(seed)
    steps: list[Step] = []
    for i in range(48):
        a, b = _box(80 + 6.0 * i, 200), _box(368 - 6.0 * i, 204)
        if iou(a, b) > 0.45:  # one box swallows the other, as NMS would have it
            # Neither person is separately visible, so neither is scored here.
            steps.append(([], [Detection(_jitter(a, rng), 0.8, "person")]))
            continue
        truth = [(1, a), (2, b)]
        dets = [Detection(_jitter(box, rng), 0.9, "person") for _, box in truth]
        steps.append((truth, dets))
    return steps


def too_fast(seed: int = 0) -> list[Step]:
    """A cyclist covering 0.7 of its own width per frame: boxes barely overlap."""
    rng = np.random.default_rng(seed)
    steps: list[Step] = []
    for i in range(20):
        truth = _box(40 + 28.0 * i, 200)
        steps.append(([(1, truth)], [Detection(_jitter(truth, rng), 0.9, "bicycle")]))
    return steps


SCENARIOS: dict[str, Callable[[int], list[Step]]] = {
    "walks behind a pillar": behind_a_pillar,
    "two people cross paths": crossing_paths,
    "fast cyclist": too_fast,
}


@dataclass(frozen=True)
class Identity:
    objects: int
    ids: int  # track ids handed out to those objects; equal to objects when perfect
    swaps: int  # times an object was given an id that belonged to another object
    tracked: float  # share of object-frames covered by a confirmed track


def score_identity(steps: list[Step], tracker: Tracker) -> Identity:
    seen: dict[int, list[int]] = {}
    owner: dict[int, int] = {}
    swaps = covered = total = 0
    for i, (truth, dets) in enumerate(steps):
        tracks = tracker.update(dets, i / FPS)
        for obj, box in truth:
            total += 1
            best = max(tracks, key=lambda tr: iou(tr.box, box), default=None)
            if best is None or iou(best.box, box) < 0.3:
                continue
            covered += 1
            history = seen.setdefault(obj, [])
            if not history or history[-1] != best.id:
                history.append(best.id)
                if owner.get(best.id, obj) != obj:
                    swaps += 1
            owner.setdefault(best.id, obj)
    objects = len({obj for truth, _ in steps for obj, _ in truth})
    ids = sum(len(set(h)) for h in seen.values())
    return Identity(objects, ids, swaps, covered / total if total else 0.0)


def compare_trackers(seeds: Iterable[int] = range(20)) -> dict[str, dict[str, dict[str, float]]]:
    """Run every scenario under both trackers, averaged over detector-noise seeds."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    seed_list = list(seeds)
    for name, build in SCENARIOS.items():
        out[name] = {}
        for label, motion in (("iou_only", False), ("motion_model", True)):
            scores = [
                score_identity(build(seed), Tracker(motion_model=motion)) for seed in seed_list
            ]
            out[name][label] = {
                "objects": scores[0].objects,
                "ids": statistics.mean(s.ids for s in scores),
                "swaps": statistics.mean(s.swaps for s in scores),
                "tracked": statistics.mean(s.tracked for s in scores),
            }
    return out


def clip_tracks(
    frames: Iterable[Timed], detector: Callable[[Frame], list[Detection]]
) -> dict[str, Any]:
    """Time each stage on a clip, and count the tracks each tracker makes of it."""
    gate = MotionGate()
    trackers = {"iou_only": Tracker(motion_model=False), "motion_model": Tracker()}
    lifetimes: dict[str, dict[int, tuple[float, float]]] = {k: {} for k in trackers}
    gate_ms: list[float] = []
    detect_ms: list[float] = []
    track_ms: list[float] = []
    for item in frames:
        started = time.perf_counter()
        gate.update(item.frame)
        gate_ms.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        dets = detector(item.frame)
        detect_ms.append((time.perf_counter() - started) * 1000)
        for name, tracker in trackers.items():
            started = time.perf_counter()
            tracks = tracker.update(dets, item.t)
            if name == "motion_model":
                track_ms.append((time.perf_counter() - started) * 1000)
            for tr in tracks:
                if tr.label == "person":
                    first, _ = lifetimes[name].get(tr.id, (item.t, item.t))
                    lifetimes[name][tr.id] = (first, item.t)

    def summary(spans: dict[int, tuple[float, float]]) -> dict[str, float]:
        lengths = sorted(b - a for a, b in spans.values())
        return {
            "person_tracks": len(lengths),
            "median_seconds": round(statistics.median(lengths), 2) if lengths else 0.0,
        }

    return {
        "frames": len(detect_ms),
        "motion_gate_ms": round(statistics.median(gate_ms), 3) if gate_ms else 0.0,
        "detector_ms": round(statistics.median(detect_ms), 1) if detect_ms else 0.0,
        "tracker_ms": round(statistics.median(track_ms), 3) if track_ms else 0.0,
        **{name: summary(spans) for name, spans in lifetimes.items()},
    }
