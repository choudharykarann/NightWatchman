from __future__ import annotations

import datetime as dt

from conftest import NOON, make_rule, make_track

from nightwatchman.orders.schema import Hours
from nightwatchman.rules import RuleEngine, Trigger
from nightwatchman.types import Track

SIZE = (1000, 1000)
ZONES = {"gate": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]}  # left half
PERSON_LEFT = (100.0, 400.0, 200.0, 600.0)
PERSON_RIGHT = (700.0, 400.0, 800.0, 600.0)


def run(
    engine: RuleEngine, tracks_at: dict[float, list[Track]], when: dt.datetime = NOON
) -> list[Trigger]:
    out: list[Trigger] = []
    for t in sorted(tracks_at):
        out += engine.step(tracks_at[t], t, when + dt.timedelta(seconds=t), SIZE)
    return out


def steady(box: tuple[float, float, float, float], seconds: float, tid: int = 1,
           label: str = "person") -> dict[float, list[Track]]:  # fmt: skip
    return {i * 0.5: [make_track(tid, box, label)] for i in range(int(seconds * 2) + 1)}


def test_presence_fires_once_after_the_dwell_time() -> None:
    engine = RuleEngine([make_rule(min_seconds=2.0)], {})
    triggers = run(engine, steady(PERSON_LEFT, 6.0))
    assert [t.t for t in triggers] == [2.0]
    assert triggers[0].summary == "person for 2s"
    assert triggers[0].track_ids == (1,)


def test_presence_respects_the_zone() -> None:
    engine = RuleEngine([make_rule(zone="gate")], ZONES)
    assert run(engine, steady(PERSON_RIGHT, 5.0)) == []
    assert len(run(engine, steady(PERSON_LEFT, 5.0, tid=2))) == 1


def test_zone_test_uses_feet_not_box_centre() -> None:
    # Top half of the frame is the zone. A tall person whose head is in it but
    # whose feet are below it is standing outside.
    zones = {"upper": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)]}
    engine = RuleEngine([make_rule(zone="upper")], zones)
    assert run(engine, steady((400.0, 200.0, 500.0, 700.0), 4.0)) == []


def test_wrong_class_is_ignored() -> None:
    engine = RuleEngine([make_rule()], {})
    assert run(engine, steady(PERSON_LEFT, 5.0, label="dog")) == []


def test_dwell_resets_when_the_subject_leaves() -> None:
    engine = RuleEngine([make_rule(min_seconds=3.0)], {})
    frames = {0.0: [make_track(1, PERSON_LEFT)], 1.0: [make_track(1, PERSON_LEFT)],
              2.0: [], 3.0: [], 4.5: [make_track(1, PERSON_LEFT)],
              5.5: [make_track(1, PERSON_LEFT)], 6.5: [make_track(1, PERSON_LEFT)],
              7.5: [make_track(1, PERSON_LEFT)]}  # fmt: skip
    # 2s present, 2.5s gone, then the clock restarts at 4.5 and reaches 3s at 7.5.
    assert [t.t for t in run(engine, frames)] == [7.5]


def test_hours_window_wraps_past_midnight() -> None:
    night = Hours(start=dt.time(23, 0), end=dt.time(5, 0))
    assert night.contains(dt.time(23, 30)) and night.contains(dt.time(2, 0))
    assert not night.contains(dt.time(12, 0)) and not night.contains(dt.time(5, 0))
    engine = RuleEngine([make_rule(hours=night)], {})
    assert run(engine, steady(PERSON_LEFT, 5.0), when=NOON) == []
    assert len(run(engine, steady(PERSON_LEFT, 5.0), when=dt.datetime(2026, 1, 1, 23, 30))) == 1


def test_min_count_needs_that_many_at_once() -> None:
    engine = RuleEngine([make_rule(min_count=2)], {})
    assert run(engine, steady(PERSON_LEFT, 5.0)) == []
    both = {i * 0.5: [make_track(1, PERSON_LEFT), make_track(2, PERSON_RIGHT)] for i in range(8)}
    triggers = run(engine, both)
    assert len(triggers) == 1
    assert triggers[0].summary.startswith("2 x person")


def test_rejected_trigger_does_not_silence_the_next_intruder() -> None:
    """No confirm() means the verifier rejected it. A second person 5s later must still fire."""
    engine = RuleEngine([make_rule(cooldown_s=60.0)], {})
    frames = steady(PERSON_LEFT, 3.0)
    frames.update({5.0 + i * 0.5: [make_track(2, PERSON_RIGHT)] for i in range(6)})
    assert [t.track_ids for t in run(engine, frames)] == [(1,), (2,)]


def test_confirmed_alert_starts_cooldown_and_never_repeats_for_that_track() -> None:
    engine = RuleEngine([make_rule(cooldown_s=10.0)], {})
    first = run(engine, steady(PERSON_LEFT, 2.0))
    assert len(first) == 1
    engine.confirm("r1", first[0].t, first[0].track_ids)
    # The reported person lingers for a minute: no second alert about them.
    assert run(engine, {3.0 + i * 0.5: [make_track(1, PERSON_LEFT)] for i in range(120)}) == []


def test_newcomer_during_cooldown_waits_for_it_to_end() -> None:
    engine = RuleEngine([make_rule(cooldown_s=10.0)], {})
    first = run(engine, steady(PERSON_LEFT, 2.0))
    engine.confirm("r1", first[0].t, first[0].track_ids)
    later = {3.0 + i * 0.5: [make_track(1, PERSON_LEFT), make_track(2, PERSON_RIGHT)]
             for i in range(30)}  # fmt: skip
    triggers = run(engine, later)
    assert [t.t for t in triggers] == [first[0].t + 10.0]
    assert 2 in triggers[0].track_ids


def test_lingering_rejected_track_is_rechecked_periodically() -> None:
    engine = RuleEngine([make_rule()], {})
    times = [t.t for t in run(engine, steady(PERSON_LEFT, 45.0))]
    assert times == [1.0, 21.0, 41.0]  # every REVERIFY_S, not every frame


def test_unattended_bag_fires_only_when_nobody_is_near() -> None:
    rule = make_rule(kind="unattended", objects=[], min_seconds=5.0, question="Bag alone?")
    assert rule.objects == ["backpack", "handbag", "suitcase"]
    bag = (500.0, 500.0, 560.0, 560.0)
    owner = (480.0, 380.0, 580.0, 600.0)

    attended = {i * 0.5: [make_track(1, bag, "backpack"), make_track(2, owner)] for i in range(30)}
    assert run(RuleEngine([rule], {}), attended) == []

    # Owner stands by the bag until t=3.5, then walks off: the timer runs from then.
    frames = {i * 0.5: [make_track(1, bag, "backpack"), make_track(2, owner)] for i in range(8)}
    frames.update({4.0 + i * 0.5: [make_track(1, bag, "backpack")] for i in range(14)})
    triggers = run(RuleEngine([rule], {}), frames)
    assert [t.t for t in triggers] == [8.5]
    assert "left with nobody near it for 5s" in triggers[0].summary


def test_carried_bag_is_not_unattended() -> None:
    rule = make_rule(kind="unattended", objects=[], min_seconds=3.0, question="Bag alone?")
    moving = {i * 0.5: [make_track(1, (100.0 + i * 60, 500.0, 160.0 + i * 60, 560.0), "suitcase")]
              for i in range(14)}  # fmt: skip
    assert run(RuleEngine([rule], {}), moving) == []


def test_patrol_checks_on_a_timer_but_only_after_motion() -> None:
    rule = make_rule(kind="patrol", objects=[], question="Fire?", patrol_every_s=10.0)
    engine = RuleEngine([rule], {})
    fired = []
    for i in range(0, 61):
        motion = i in (0, 25)  # the scene moves at t=0 and t=25 only
        fired += [tr.t for tr in engine.step([], float(i), NOON, SIZE, motion)]
    assert fired == [0.0, 25.0]  # still scene: no repeated model calls
