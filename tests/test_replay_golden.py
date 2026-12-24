"""Recorded footage as a regression test.

Replays a real clip through the real detector and compares the triggers with a
committed golden file. If a change to the motion gate, detector post-processing,
tracker or rule engine alters *when* an order fires on known footage, this
fails. The vision model is not involved: triggers are its input, and they must
be reproducible on their own.

Regenerate after an intended change with:  NWM_UPDATE_GOLDEN=1 pytest -m assets
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import NOON, make_rule

from nightwatchman.detect import YoloxDetector
from nightwatchman.pipeline import Watcher
from nightwatchman.sources import open_source

GOLDEN = Path(__file__).parent / "golden" / "people-detection.json"
ZONES = {"doorway": [(0.0, 0.0), (0.45, 0.0), (0.45, 1.0), (0.0, 1.0)]}


def triggers(root: Path) -> list[dict[str, object]]:
    rules = [
        make_rule(id="anyone", min_seconds=1.0),
        make_rule(id="doorway", zone="doorway", min_seconds=2.0),
        make_rule(id="three", min_count=3, min_seconds=1.0),
    ]
    watcher = Watcher(
        source="people-detection.mp4",
        rules=rules,
        zones=ZONES,
        detector=YoloxDetector(root / "models/yolox_s.onnx"),
        verifier=None,
        start_time=NOON,
        sync=True,
    )
    watcher.run(open_source(str(root / "data/clips/people-detection.mp4"), fps=8))
    return [{"rule": e.rule_id, "at": e.at[11:19], "trigger": e.trigger} for e in watcher.events]


@pytest.mark.assets
def test_people_clip_triggers_match_golden(assets: Path) -> None:
    got = triggers(assets)
    if os.environ.get("NWM_UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=2) + "\n")
    want = json.loads(GOLDEN.read_text())
    assert [g["rule"] for g in got] == [w["rule"] for w in want]

    # ONNX Runtime may differ by a frame across CPUs; allow one second of slack.
    def seconds(clock: str) -> int:
        h, m, s = (int(part) for part in clock.split(":"))
        return h * 3600 + m * 60 + s

    for g, w in zip(got, want, strict=True):
        assert abs(seconds(str(g["at"])) - seconds(str(w["at"]))) <= 1, (g, w)


@pytest.mark.assets
def test_detector_finds_the_pedestrians(assets: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(assets / "data/clips/vtest.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    ok, frame = cap.read()
    assert ok
    detections = YoloxDetector(assets / "models/yolox_s.onnx")(frame)
    people = [d for d in detections if d.label == "person"]
    assert len(people) >= 4
    h, w = frame.shape[:2]
    for d in people:
        x1, y1, x2, y2 = d.box
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h  # boxes are in image pixels


@pytest.mark.assets
def test_hallway_tripwire_fires_on_real_footage_with_the_committed_lock(assets: Path) -> None:
    """The example's compiled rules, the real detector and tracker, no vision model."""
    from nightwatchman.orders import load_rules

    rules, zones = load_rules(assets / "examples/hallway.yaml", None)
    assert [(r.kind, r.line, r.direction) for r in rules] == [
        ("crossing", "hallway", "left"),
        ("crossing", "hallway", "any"),
    ]
    watcher = Watcher(source="hallway", rules=rules, zones=zones, verifier=None, tamper=False,
                      detector=YoloxDetector(assets / "models/yolox_s.onnx"),
                      start_time=NOON)  # fmt: skip
    watcher.run(open_source(str(assets / "data/clips/people-detection.mp4"), fps=8.0))
    seen = [(e.at[11:], e.trigger) for e in watcher.events]
    assert ("12:00:03", "person crossed line 'hallway' heading up") in seen
    assert ("12:00:16", "person crossed line 'hallway' heading left") in seen
    assert not any("heading right" in trigger for _, trigger in seen)
