from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import NOON, FakeLLM, make_rule, make_track

from nightwatchman.geometry import segments_cross
from nightwatchman.orders import OrdersError, load_rules, read_orders
from nightwatchman.orders.compiler import draft_schema
from nightwatchman.orders.schema import Rule
from nightwatchman.rules import RuleEngine, Trigger
from nightwatchman.types import Track

SIZE = (1000, 1000)
LINES = {"door": [(0.5, 0.0), (0.5, 1.0)]}  # a vertical line down the middle


def crossing_rule(**overrides: Any) -> Rule:
    return make_rule(kind="crossing", line="door", question="Did someone cross?", **overrides)


def walker(xs: list[float], tid: int = 1, velocity: tuple[float, float] = (0.0, 0.0)) -> dict[
    float, list[Track]
]:  # fmt: skip
    """A person whose feet are at x, one position every 0.5 s."""
    out: dict[float, list[Track]] = {}
    for i, x in enumerate(xs):
        track = make_track(tid, (x - 50.0, 400.0, x + 50.0, 600.0), t=i * 0.5)
        track.velocity = velocity
        out[i * 0.5] = [track]
    return out


def run(engine: RuleEngine, tracks_at: dict[float, list[Track]]) -> list[Trigger]:
    out: list[Trigger] = []
    for t in sorted(tracks_at):
        out += engine.step(tracks_at[t], t, NOON, SIZE)
    return out


def test_segments_cross_only_when_they_properly_intersect() -> None:
    assert segments_cross((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_cross((0, 0), (4, 4), (0, 10), (10, 0))  # stops short
    assert not segments_cross((0, 0), (10, 0), (0, 5), (10, 5))  # parallel
    assert not segments_cross((0, 0), (5, 5), (0, 10), (10, 0))  # ends exactly on the line


def test_walking_across_the_line_triggers_once_with_the_heading() -> None:
    engine = RuleEngine([crossing_rule()], LINES)
    triggers = run(engine, walker([300, 400, 480, 560, 640, 720]))
    assert len(triggers) == 1
    assert triggers[0].t == 1.5  # the frame where the feet passed x = 500
    assert triggers[0].summary == "person crossed line 'door' heading right"


def test_walking_up_to_the_line_and_back_does_not_trigger() -> None:
    engine = RuleEngine([crossing_rule()], LINES)
    assert run(engine, walker([300, 400, 480, 490, 420, 300])) == []


def test_direction_filter_ignores_people_going_the_other_way() -> None:
    engine = RuleEngine([crossing_rule(direction="left")], LINES)
    assert run(engine, walker([300, 480, 560, 700])) == []
    engine = RuleEngine([crossing_rule(direction="left")], LINES)
    assert len(run(engine, walker([700, 560, 480, 300]))) == 1


def test_heading_comes_from_the_motion_model_when_it_has_one() -> None:
    # The last step is jitter straight down, but the track has been moving left.
    engine = RuleEngine([crossing_rule()], LINES)
    triggers = run(engine, walker([560, 520, 480], velocity=(-80.0, 5.0)))
    assert triggers[0].summary.endswith("heading left")


def test_a_crossing_during_the_retrigger_gap_is_held_not_lost() -> None:
    engine = RuleEngine([crossing_rule()], LINES)
    first = walker([400, 480, 560, 640, 720, 800, 880, 900, 910, 920])
    second = walker([100, 200, 300, 480, 560, 600, 640, 680, 720, 760], tid=2)
    both = {t: first[t] + second[t] for t in first}
    triggers = run(engine, both)
    # Track 1 crosses at 1.0 s; track 2 at 2.0 s, inside the 3 s gap, and is reported after it.
    assert [(tr.t, tr.track_ids) for tr in triggers] == [(1.0, (1,)), (4.0, (2,))]


def test_orders_file_reads_lines_and_keeps_them_apart_from_zones(tmp_path: Path) -> None:
    path = tmp_path / "orders.yaml"
    path.write_text(
        "zones:\n  yard: [[0, 0], [1, 0], [1, 1]]\n"
        "lines:\n  door: [[0.5, 0], [0.5, 1]]\n"
        "orders:\n  - Tell me when anyone crosses the door line going right.\n"
    )
    orders = read_orders(path)
    assert orders.zones["door"] == [(0.5, 0.0), (0.5, 1.0)]
    schema = draft_schema(orders.zones)["properties"]
    assert schema["zone"]["enum"] == ["yard", None]
    assert schema["line"]["enum"] == ["door", None]
    assert "crossing" in schema["kind"]["enum"]

    draft = {"kind": "crossing", "objects": ["person"], "zone": None, "line": "door",
             "direction": "right", "hours_start": None, "hours_end": None, "min_seconds": 0,
             "min_count": 1, "question": "Is a person crossing the line?"}  # fmt: skip
    rules, _ = load_rules(path, FakeLLM(draft))
    assert (rules[0].kind, rules[0].line, rules[0].direction) == ("crossing", "door", "right")


def test_crossing_is_not_offered_without_a_line_and_bad_lines_are_refused(tmp_path: Path) -> None:
    assert "crossing" not in draft_schema({})["properties"]["kind"]["enum"]
    path = tmp_path / "orders.yaml"
    path.write_text("lines:\n  door: [[0.5, 0], [0.5, 1], [1, 1]]\norders:\n  - Anything.\n")
    with pytest.raises(OrdersError, match="exactly 2 points"):
        read_orders(path)
    path.write_text(
        "orders:\n  - text: Someone crosses.\n"
        "    rule: {kind: crossing, objects: [person], line: nowhere, question: 'Crossed?'}\n"
    )
    with pytest.raises(OrdersError, match="unknown line"):
        load_rules(path)


def test_verifier_is_told_the_crossing_itself_is_already_settled() -> None:
    import numpy as np
    from conftest import CONFIRM

    from nightwatchman.verify import Verifier

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    llm = FakeLLM(CONFIRM)
    Verifier(llm, second_look=False).verify(crossing_rule(), "person crossed", [frame], [])
    assert "already established that the subject crossed the line" in llm.calls[0][0]
    llm = FakeLLM(CONFIRM)
    Verifier(llm, second_look=False).verify(make_rule(), "person for 2s", [frame], [])
    assert "already established" not in llm.calls[0][0]  # presence prompt is unchanged
