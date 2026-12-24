"""Senses: the plug-in contract, each built-in sense, and the path to an alert.

Positives here are synthetic: outlines and textures that move the way the
event does. What the built-ins do on real footage is in the asset tests at the
bottom and in the README.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import CONFIRM, NOON, FakeLLM, make_rule, make_track

from nightwatchman import senses
from nightwatchman.detect import YoloxDetector
from nightwatchman.geometry import Box
from nightwatchman.orders import OrdersError, load_rules, read_orders
from nightwatchman.orders.compiler import PROMPT, _sense_prompt, compile_order, draft_schema
from nightwatchman.orders.schema import Rule
from nightwatchman.pipeline import Watcher
from nightwatchman.rules import RuleEngine
from nightwatchman.senses import Sense, Signal, View, base, make_senses, register
from nightwatchman.sources import Timed, open_source
from nightwatchman.track import Tracker
from nightwatchman.types import Detection, Track
from nightwatchman.verify import Verifier

BLANK = np.zeros((480, 640, 3), dtype=np.uint8)
STANDING: Box = (300.0, 150.0, 360.0, 350.0)  # 60 wide, 200 tall
LYING: Box = (250.0, 300.0, 450.0, 360.0)  # 200 wide, 60 tall, on the floor


def sense_rule(name: str, **overrides: Any) -> Rule:
    return make_rule(
        **{"kind": "sense", "sense": name, "objects": [], "min_seconds": 0.0, **overrides}
    )


@pytest.fixture
def temporary_sense() -> Iterator[type[Sense]]:
    """A sense that exists only for one test."""

    class Knock(Sense):
        name = "knock"
        watches_for = "someone knocking on the door"
        phrases = ("knocks", "bangs on the door")
        example = ("Tell me if someone knocks.", "Is someone knocking on the door?")
        verifier_note = "A vibration sensor felt three taps."

        def update(self, view: View) -> list[Signal]:
            return [Signal("knock", view.t, "three taps", ((0.0, 0.0, 10.0, 10.0),))]

    yield register(Knock)
    del base._REGISTRY["knock"]


# -- the contract ----------------------------------------------------------------


def test_builtin_senses_are_registered_with_everything_the_compiler_needs() -> None:
    assert list(senses.available()) == ["fall", "flame", "running", "unusual"]
    for plugin in senses.available().values():
        assert plugin.watches_for and plugin.phrases and plugin.verifier_note
        assert plugin.example[1].endswith("?")


def test_registering_a_sense_teaches_the_compiler_about_it(
    temporary_sense: type[Sense],
) -> None:
    """No change to the compiler: the prompt and the schema are built from the registry."""
    lines, examples = _sense_prompt()
    assert '"knock": someone knocking on the door' in lines
    assert "Order: Tell me if someone knocks." in examples and '"sense":"knock"' in examples
    schema = draft_schema({})
    assert "knock" in schema["properties"]["sense"]["enum"]
    assert "sense" in schema["properties"]["kind"]["enum"]

    llm = FakeLLM({"kind": "sense", "objects": [], "zone": None, "line": None,
                   "direction": "any", "sense": "knock", "hours_start": "22:00",
                   "hours_end": "06:00", "min_seconds": 0, "min_count": 1,
                   "question": "Is someone knocking on the door?"})  # fmt: skip
    rule = compile_order("Tell me if someone knocks at night.", {}, llm)
    assert (rule.kind, rule.sense, rule.objects) == ("sense", "knock", [])
    assert rule.hours is not None and "someone knocking on the door" in llm.calls[0][0]


def test_the_prompt_template_and_its_examples_still_fill_in() -> None:
    lines, examples = _sense_prompt()
    text = PROMPT.format(classes="person", zones="x", lines="y", order="z",
                         senses=lines, sense_examples=examples)  # fmt: skip
    assert text.count('"sense":null') == 6 and text.count('"kind":"sense"') == 4


def test_register_rejects_incomplete_duplicate_and_badly_named_senses() -> None:
    class NoNote(Sense):
        name, watches_for, phrases = "nonote", "x", ("x",)
        example = ("o", "q?")

    with pytest.raises(TypeError, match="verifier_note"):
        register(NoNote)

    class Clash(NoNote):
        name, verifier_note = "fall", "n"

    with pytest.raises(ValueError, match="already registered"):
        register(Clash)

    class Shouting(Clash):
        name = "Loud Noise"

    with pytest.raises(ValueError, match="lower-case"):
        register(Shouting)
    assert "nonote" not in senses.available()


def test_a_broken_plugin_is_reported_and_skipped(
    monkeypatch: pytest.MonkeyPatch, temporary_sense: type[Sense]
) -> None:
    class Entry:
        def __init__(self, name: str, loads: object) -> None:
            self.name, self._loads = name, loads

        def load(self) -> object:
            if isinstance(self._loads, Exception):
                raise self._loads
            return self._loads

    found = [Entry("good", temporary_sense), Entry("bad", ImportError("no such module"))]
    monkeypatch.setattr(base, "entry_points", lambda group: found)
    assert base.load_plugins() == ["bad"]
    assert "knock" in senses.available()


def test_rules_only_accept_installed_senses_and_take_their_classes() -> None:
    assert sense_rule("fall").objects == ["person"]
    assert sense_rule("flame").objects == []
    assert make_rule(sense="fall").sense is None  # ignored on a rule that is not a sense rule
    with pytest.raises(ValueError, match="unknown sense 'earthquake'"):
        sense_rule("earthquake")
    with pytest.raises(ValueError, match="unknown sense"):
        make_senses(["earthquake"])


def test_the_example_orders_load_without_a_model() -> None:
    rules, _ = load_rules(Path(__file__).parent.parent / "examples/senses.yaml", None)
    assert [(r.kind, r.sense) for r in rules] == [
        ("sense", "flame"), ("sense", "fall"), ("sense", "running"), ("sense", "unusual"),
    ]  # fmt: skip
    assert rules[2].hours is not None and rules[1].objects == ["person"]


def test_a_broken_orders_file_is_an_orders_error_not_a_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "orders.yaml"
    bad.write_text("orders:\n  - text: x\n    rule: {question: Is it?}\n")
    with pytest.raises(OrdersError, match="not valid YAML"):
        read_orders(bad)


# -- fall --------------------------------------------------------------------------


def blend(a: Box, b: Box, share: float) -> Box:
    return tuple(x + (y - x) * share for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def posture(times: list[tuple[float, Box]], fps: float = 8.0) -> Iterator[tuple[float, Box]]:
    """Boxes at ``fps`` passing through the given (time, box) points in straight lines."""
    for (t0, a), (t1, b) in zip(times, times[1:], strict=False):
        steps = max(1, round((t1 - t0) * fps))
        for i in range(steps):
            yield t0 + i / fps, blend(a, b, i / steps)
    yield times[-1]


def fall_signals(
    boxes: Iterator[tuple[float, Box]], tracker: Tracker | None = None
) -> list[Signal]:
    """Run boxes through the real tracker (so ids can break as they would) and the sense."""
    tracker, sense, out = tracker or Tracker(), senses.fall.Fall(), []
    for t, box in boxes:
        tracks = tracker.update([Detection(box, 0.9, "person")], t)
        out += sense.update(View(BLANK, tracks, t))
    return out


def test_a_fast_drop_that_stays_down_is_a_fall() -> None:
    found = fall_signals(posture([(0, STANDING), (2, STANDING), (2.6, LYING), (5, LYING)]))
    assert found and 3.3 <= found[0].t <= 4.0  # a second after landing, not during the fall
    assert "upright to lying down in 0." in found[0].detail


def test_a_fall_is_still_seen_when_the_tracker_gives_the_person_a_new_id() -> None:
    """Tall box, then at once a wide box that barely overlaps it: a new track id."""
    jump = [(0, STANDING), (2, STANDING)]
    boxes = [*posture(jump), *[(2.125 + i / 8, LYING) for i in range(24)]]
    tracker = Tracker()
    found = fall_signals(iter(boxes), tracker)
    assert found, "the lying person was not connected to the standing one"
    assert len({s.track_ids for s in found}) == 1


@pytest.mark.parametrize(
    "story",
    [
        pytest.param(
            [(0, STANDING), (2, STANDING), (6.5, LYING), (9, LYING)], id="lies down slowly"
        ),
        pytest.param(
            [
                (0, STANDING),
                (2, STANDING),
                (2.6, (290.0, 230.0, 390.0, 350.0)),
                (5, (290.0, 230.0, 390.0, 350.0)),
            ],
            id="sits down",
        ),  # fmt: skip
        pytest.param(
            [
                (0, STANDING),
                (2, (300.0, 300.0, 360.0, 480.0)),
                (2.6, (270.0, 420.0, 400.0, 480.0)),
                (5, (270.0, 420.0, 400.0, 480.0)),
            ],
            id="walks out of the bottom of the picture",
        ),  # fmt: skip
        pytest.param([(0, LYING), (5, LYING)], id="was lying there all along"),
        pytest.param(
            [
                (0, STANDING),
                (2, STANDING),
                (2.6, LYING),
                (3.0, LYING),
                (3.4, STANDING),
                (6, STANDING),
            ],
            id="trips and gets straight up",
        ),  # fmt: skip
    ],
)
def test_what_is_not_a_fall(story: list[tuple[float, Box]]) -> None:
    assert fall_signals(posture(story)) == []


# -- running -----------------------------------------------------------------------


def mover(heights_per_s: float, seconds: float = 3.0, jitter: float = 0.0) -> list[Signal]:
    rng, sense, out = np.random.default_rng(1), senses.running.Running(), []
    track = make_track(1, (0.0, 100.0, 40.0, 200.0))  # 100 px tall
    for i in range(1, int(seconds * 8)):
        t = i / 8
        x = heights_per_s * 100.0 * t + float(rng.normal(0, jitter))
        track.box = (x, 100.0, x + 40.0, 200.0)
        track.path.append((t, x + 20.0, 150.0))
        out += sense.update(View(BLANK, [track], t))
    return out


def test_running_is_measured_in_body_heights_per_second() -> None:
    found = mover(2.5)
    assert found and "2.5 body heights per second" in found[0].detail
    assert found[0].t <= 1.6
    assert mover(0.9) == []  # a brisk walk
    assert mover(0.0, jitter=12.0) == []  # standing still with a shaky box


# -- flame -------------------------------------------------------------------------

ORANGE, YELLOW = (20, 120, 240), (120, 235, 255)  # BGR


def burning(
    seconds: float, *, hot: bool = True, flicker: bool = True, drift: int = 0
) -> list[Signal]:
    rng, sense, out = np.random.default_rng(5), senses.flame.Flame(), []
    for i in range(int(seconds * 8)):
        frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        x0 = 260 + drift * i
        height = int(rng.integers(80, 141)) if flicker else 110
        lean = int(rng.integers(-10, 11)) if flicker else 0
        frame[380 - height : 380, x0 + lean : x0 + lean + 110] = ORANGE
        if hot:
            frame[380 - height // 2 : 380, x0 + lean + 30 : x0 + lean + 80] = YELLOW
        out += sense.update(View(frame, [], i / 8))
    return out


def test_a_flickering_fire_coloured_area_with_a_hot_core_is_a_flame() -> None:
    found = burning(4.0)
    assert found and 1.4 <= found[0].t <= 2.6
    assert found[0].track_ids == () and len(found[0].boxes) == 1
    x1, y1, x2, y2 = found[0].boxes[0]
    assert 200 < x1 < x2 < 440 and 200 < y1 < y2 <= 384  # the box is where the fire is


def test_what_is_not_a_flame() -> None:
    assert burning(4.0, flicker=False) == []  # an orange lamp
    assert burning(4.0, hot=False) == []  # an orange jacket flapping
    assert burning(4.0, drift=12) == []  # something orange and bright walking past


# -- from a signal to an alert -----------------------------------------------------

SIZE = (640, 480)


def signal(sense: str = "fall", t: float = 0.0, ids: tuple[int, ...] = (7,), region: int = 0,
           box: Box = LYING) -> Signal:  # fmt: skip
    return Signal(sense, t, "measured something", (box,), ids, region)


def test_a_signal_becomes_one_trigger_per_subject_not_one_per_frame() -> None:
    engine = RuleEngine([sense_rule("fall")], {})
    fired = []
    for i in range(80):  # ten seconds of the same person on the floor
        fired += engine.step([], i / 8, NOON, SIZE, signals=[signal(t=i / 8)])
    assert len(fired) == 1 and fired[0].track_ids == (7,)
    assert fired[0].summary == "fall sensor: measured something"
    # Someone else falls: that is a new subject and is not swallowed.
    other = engine.step([], 10.5, NOON, SIZE, signals=[signal(t=10.5, ids=(8,))])
    assert [tr.track_ids for tr in other] == [(8,)]


def test_a_sense_rule_obeys_its_zone_its_hold_time_and_the_other_senses() -> None:
    zones = {"floor": [(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)]}
    rule = sense_rule("fall", zone="floor", min_seconds=3.0)
    engine = RuleEngine([rule], zones)
    up_high: Box = (250.0, 60.0, 450.0, 120.0)
    assert engine.step([], 0.0, NOON, SIZE, signals=[signal(box=up_high)]) == []
    assert engine.step([], 0.1, NOON, SIZE, signals=[signal("flame", ids=(), region=3)]) == []
    fired = []
    for i in range(40):
        fired += [(i / 8, tr) for tr in engine.step([], 1 + i / 8, NOON, SIZE, signals=[signal()])]
    assert len(fired) == 1 and fired[0][0] == pytest.approx(3.0)
    assert "in zone 'floor'" in fired[0][1].summary


def test_something_without_a_track_is_remembered_by_where_it_is() -> None:
    engine = RuleEngine([sense_rule("flame")], {})
    fired = []
    for i in range(40):
        fired += engine.step([], i / 8, NOON, SIZE, signals=[signal("flame", ids=(), region=5)])
    assert len(fired) == 1 and fired[0].track_ids == (-6,)
    elsewhere = engine.step([], 5.5, NOON, SIZE, signals=[signal("flame", ids=(), region=9)])
    assert len(elsewhere) == 1  # a second fire in another part of the picture


def test_the_verifier_is_told_what_the_sense_measured_and_what_fools_it() -> None:
    llm = FakeLLM(CONFIRM)
    rule = sense_rule("fall", question="Is a person lying on the ground?")
    Verifier(llm).verify(rule, "fall sensor: went down in 0.6s", [BLANK], [LYING])
    prompt = llm.calls[0][0]
    assert "fall sensor: went down in 0.6s" in prompt
    assert "sitting, kneeling or bending over is not a fall" in prompt


def test_only_senses_that_an_order_uses_are_running() -> None:
    quiet = Watcher(source="t", rules=[make_rule()], zones={}, detector=None, verifier=None)
    assert quiet.senses == []
    busy = Watcher(source="t", rules=[sense_rule("flame"), sense_rule("fall", id="r2")],
                   zones={}, detector=None, verifier=None)  # fmt: skip
    assert [s.name for s in busy.senses] == ["fall", "flame"]


def test_a_fire_on_camera_becomes_an_alert_with_no_detector_at_all(tmp_path: Path) -> None:
    """Pixels -> flame sense -> rule -> vision model -> alert, end to end."""
    rng = np.random.default_rng(5)

    def video() -> Iterator[Timed]:
        for i in range(40):
            frame = np.full((480, 640, 3), 40, dtype=np.uint8)
            if i >= 8:
                height, lean = int(rng.integers(80, 141)), int(rng.integers(-10, 11))
                frame[380 - height : 380, 260 + lean : 370 + lean] = ORANGE
                frame[380 - height // 2 : 380, 290 + lean : 340 + lean] = YELLOW
            yield Timed(frame, i / 8)

    llm = FakeLLM({**CONFIRM, "description": "Flames rise from the floor."})
    watcher = Watcher(source="t", rules=[sense_rule("flame", question="Are there flames?")],
                      zones={}, detector=None, verifier=Verifier(llm), start_time=NOON,
                      sync=True, tamper=False, media_dir=tmp_path)  # fmt: skip
    stats = watcher.run(video())
    assert stats.confirmed == 1 and stats.signals > 0
    event = watcher.events[0]
    assert event.status == "confirmed" and event.trigger.startswith("flame sensor:")
    assert event.description == "Flames rise from the floor."


# -- real footage ------------------------------------------------------------------


@pytest.mark.assets
def test_flame_sees_the_real_house_fire_within_seconds(assets: Path) -> None:
    sense, first = senses.flame.Flame(), None
    for item in open_source(str(assets / "data/clips/house-fire-jlagran.webm"), fps=8.0):
        if sense.update(View(item.frame, [], item.t)):
            first = item.t
            break
    assert first is not None and first < 5.0


@pytest.mark.assets
def test_every_sense_stays_quiet_on_people_walking_and_working(assets: Path) -> None:
    """Orange vests, yellow hard hats, people passing close: nothing to report."""
    detector = YoloxDetector(assets / "models/yolox_s.onnx")
    for clip in ("worker-zone-detection.mp4", "people-detection.mp4"):
        tracker, running = Tracker(), make_senses(list(senses.available()))
        for item in open_source(str(assets / "data/clips" / clip), fps=8.0):
            tracks: list[Track] = tracker.update(detector(item.frame), item.t)
            view = View(item.frame, tracks, item.t)
            found = [s for sense in running for s in sense.update(view)]
            assert found == [], f"{clip} at {item.t:.1f}s: {found[0].sense}: {found[0].detail}"
