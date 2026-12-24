"""The sense that learns a camera's habits, on a simulated corridor.

People walk left to right along one path at walking pace, as they would past a
shop front. The simulation is the ground truth: anything else is the anomaly.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import NOON, make_rule

from nightwatchman.pipeline import Watcher
from nightwatchman.senses import Signal, View
from nightwatchman.senses.unusual import Habits, Unusual, around, cell_of, share
from nightwatchman.sources import Timed
from nightwatchman.types import Detection, Track

W, H, FPS = 640, 480, 4.0
BLANK = np.zeros((H, W, 3), dtype=np.uint8)
TALL = 100.0  # a person is 100 px tall, so 100 px/s is one body height per second


class Corridor:
    """Feeds one simulated person at a time through a sense, on a running clock."""

    def __init__(self, sense: Unusual, seed: int = 0) -> None:
        self.sense, self.rng, self.t, self.next_id = sense, np.random.default_rng(seed), 0.0, 1
        self.when: dt.datetime | None = None

    def person(self, start: tuple[float, float], velocity: tuple[float, float],
               seconds: float, jitter: float = 3.0) -> list[Signal]:  # fmt: skip
        """Someone appears at ``start`` (feet, px) and moves at ``velocity`` px/s."""
        track = Track(self.next_id, (0.0, 0.0, 1.0, 1.0), 0.9, self.t, self.t, hits=5)
        track.labels["person"] += 1
        self.next_id += 1
        out: list[Signal] = []
        for i in range(int(seconds * FPS)):
            x = start[0] + velocity[0] * i / FPS + float(self.rng.normal(0, jitter))
            y = start[1] + velocity[1] * i / FPS + float(self.rng.normal(0, jitter))
            if not (0 <= x < W and 0 <= y < H):
                break
            track.box = (x - 20.0, y - TALL, x + 20.0, y)
            track.velocity, track.last_seen = velocity, self.t
            track.path.append((self.t, x, y - TALL / 2))
            out += self.sense.update(View(BLANK, [track], self.t, self.when))
            self.t += 1 / FPS
        self.t += 3.0  # the corridor is empty for a moment; the track is learned
        self.sense.update(View(BLANK, [], self.t, self.when))
        return out

    def walker(self) -> list[Signal]:
        """The normal thing: left to right along the path at about 0.8 heights/s."""
        pace = float(self.rng.normal(80.0, 8.0))
        return self.person((10.0, float(self.rng.normal(330.0, 12.0))), (pace, 0.0), 7.5)

    def learn(self, walkers: int) -> None:
        for _ in range(walkers):
            self.walker()


def learned(walkers: int = 160, seed: int = 0) -> Corridor:
    corridor = Corridor(Unusual(), seed)
    corridor.learn(walkers)
    return corridor


def test_rule_of_succession_and_the_grid() -> None:
    assert share(0, 0) == 0.5 and share(0, 98) == pytest.approx(0.01)
    assert cell_of(0.0, 0.0) == 0 and cell_of(0.999, 0.999) == 95 and cell_of(1.5, -1.0) == 11
    assert len(around(0)) == 4 and len(around(13)) == 9


def test_it_cannot_call_anything_rare_until_it_has_seen_enough() -> None:
    """Thirty walkers are not enough to know that nobody uses the top corner."""
    young = learned(30)
    assert young.person((560.0, 130.0), (0.0, 0.0), 6.0) == []
    grown = learned(160)
    found = grown.person((560.0, 130.0), (0.0, 0.0), 6.0)
    assert found and found[0].detail == "person where 0 of 160 seen before came"
    assert found[0].t - (grown.t - 3.0 - 6.0) < 2.5  # about HOLD_S after appearing


def test_someone_walking_against_the_flow() -> None:
    found = learned().person((630.0, 330.0), (-80.0, 0.0), 7.5)
    assert found and "heading left where 0 of" in found[0].detail


def test_someone_running_where_everyone_walks() -> None:
    found = learned().person((10.0, 330.0), (260.0, 0.0), 2.4)
    assert found and "faster than all but 0 of 160 seen before" in found[0].detail


def test_someone_standing_around_where_everyone_passes_through() -> None:
    found = learned().person((300.0, 330.0), (0.0, 0.0), 30.0, jitter=1.0)
    assert found and "in one spot for" in found[0].detail
    assert "longer than all but 0 of 160" in found[0].detail


def test_someone_there_at_an_hour_when_nobody_is() -> None:
    corridor = Corridor(Unusual())
    for day in (1, 2):
        corridor.when = dt.datetime(2026, 3, day, 14, 0)
        corridor.learn(80)
    corridor.when = dt.datetime(2026, 3, 3, 3, 0)
    assert corridor.walker() == []  # two days is not enough to know the nights are empty
    corridor.when = dt.datetime(2026, 3, 3, 14, 0)
    corridor.learn(40)
    corridor.when = dt.datetime(2026, 3, 4, 3, 0)
    found = corridor.walker()
    assert found and "at 03:00, an hour when 1 of 201 seen before were here" in found[0].detail


def test_ordinary_people_are_left_alone() -> None:
    """After learning, how many of 300 more ordinary walkers get reported."""
    corridor = learned(200, seed=1)
    flagged = sum(1 for _ in range(300) if corridor.walker())
    assert flagged <= 9, f"{flagged} of 300 ordinary walkers were reported"


def test_a_busy_square_does_not_drown_in_alarms() -> None:
    """Everyone goes somewhere different, so everyone does something a bit rare.

    The alarm level follows what tracks here usually reach, so the rate stays low.
    """
    corridor = Corridor(Unusual(), seed=2)

    def wanderer() -> list[Signal]:
        rng = corridor.rng
        angle, pace = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(40.0, 110.0))
        start = (float(rng.uniform(60, 580)), float(rng.uniform(130, 440)))
        return corridor.person(start, (pace * math.cos(angle), pace * math.sin(angle)), 4.0)

    for _ in range(300):
        wanderer()
    flagged = sum(1 for _ in range(300) if wanderer())
    assert flagged <= 12, f"{flagged} of 300 wanderers were reported"


def test_it_gets_used_to_things() -> None:
    """The corner stops being news once people have used it for a while."""
    corridor = learned()
    reported = [bool(corridor.person((560.0, 130.0), (0.0, 0.0), 6.0)) for _ in range(6)]
    assert reported[0] and not any(reported[2:])


def test_habits_survive_a_restart(tmp_path: Path) -> None:
    corridor = learned()
    path = tmp_path / "front-door.unusual.json"
    corridor.sense.save(path)
    again = Unusual()
    again.load(path)
    assert again.habits["person"] == corridor.sense.habits["person"]
    assert isinstance(again.habits["person"], Habits)
    found = Corridor(again).person((560.0, 130.0), (0.0, 0.0), 6.0)
    assert found and "where 0 of 160 seen before came" in found[0].detail


class OneWalker:
    """A detector that reports one person walking right, whatever the frame shows."""

    def __init__(self) -> None:
        self.i = 0

    def __call__(self, image: np.ndarray) -> list[Detection]:
        x = 20.0 + 10.0 * self.i
        self.i += 1
        return [Detection((x, 230.0, x + 40.0, 330.0), 0.9, "person")]


def frames(n: int = 40) -> list[Timed]:
    rng = np.random.default_rng(0)
    return [Timed(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), i / 8) for i in range(n)]


def test_a_live_watch_remembers_and_a_replay_does_not(tmp_path: Path) -> None:
    rule = make_rule(kind="sense", sense="unusual", objects=[], min_seconds=0.0)
    common = {"source": "rtsp://cam/1", "rules": [rule], "zones": {}, "verifier": None,
              "start_time": NOON, "tamper": False}  # fmt: skip

    Watcher(detector=OneWalker(), **common).run(frames())  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []  # a replay leaves no memory behind

    live = Watcher(detector=OneWalker(), memory_dir=tmp_path, **common)  # type: ignore[arg-type]
    live.run(frames())
    saved = tmp_path / "rtsp-cam-1.unusual.json"
    assert saved.exists()

    later = Watcher(detector=OneWalker(), memory_dir=tmp_path, **common)  # type: ignore[arg-type]
    sense = later.senses[0]
    assert isinstance(sense, Unusual) and sense.habits["person"].tracks == 1
    assert sense.habits["person"].hours[12] == 1


def test_only_things_that_move_by_themselves_are_learned() -> None:
    sense = Unusual()
    bowl = Track(1, (100.0, 100.0, 140.0, 140.0), 0.9, 0.0, 0.0, hits=5)
    bowl.labels["bowl"] += 1
    sense.update(View(BLANK, [bowl], 0.0))
    sense.flush()
    assert sense.habits == {}


def test_the_picture_of_what_was_learned_is_the_frame_plus_a_caption() -> None:
    from nightwatchman.annotate import habits_picture
    from nightwatchman.senses.unusual import COLS, ROWS

    habits = learned(40).sense.habits["person"]
    came = [n / habits.tracks for n in habits.place]
    ways = [0 if habits.moving[c] else None for c in range(COLS * ROWS)]
    picture = habits_picture(BLANK + 60, came, ways, COLS, ROWS, "40 x person")
    assert picture.shape[1] == W and picture.shape[0] > H
    path_row, far_corner = picture[330, 320], picture[40, 600]
    assert int(path_row.sum()) > int(far_corner.sum())  # the path is lit, the corner is not
