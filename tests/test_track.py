from __future__ import annotations

from nightwatchman.track import IouTracker
from nightwatchman.types import Detection


def det(x: float, score: float = 0.9, label: str = "person") -> Detection:
    return Detection((x, 100.0, x + 40.0, 180.0), score, label)


def walk(tracker: IouTracker, xs: list[float], dt: float = 0.125, **kw: object) -> list[set[int]]:
    """Feed one detection per frame; return the visible confirmed ids per frame."""
    return [
        {t.id for t in tracker.update([det(x, **kw)], i * dt)}  # type: ignore[arg-type]
        for i, x in enumerate(xs)
    ]


def test_track_is_confirmed_after_min_hits_and_keeps_one_id() -> None:
    seen = walk(IouTracker(min_hits=3), [100, 105, 110, 115, 120])
    assert seen[:2] == [set(), set()]  # not confirmed yet: single-frame blips never alert
    assert seen[2:] == [{1}, {1}, {1}]


def test_low_confidence_detection_keeps_a_track_alive_but_never_starts_one() -> None:
    tracker = IouTracker(min_hits=1)
    assert [t.id for t in tracker.update([det(100)], 0.0)] == [1]
    # Partially occluded: score drops below the "high" bar but still matches.
    assert [t.id for t in tracker.update([det(104, score=0.35)], 0.125)] == [1]
    # A weak detection far away is noise, not a new object.
    assert tracker.update([det(400, score=0.35)], 0.25) == []
    assert tracker._next_id == 2


def test_track_survives_a_short_gap_and_expires_after_a_long_one() -> None:
    tracker = IouTracker(min_hits=1, max_age_s=1.5)
    tracker.update([det(100)], 0.0)
    assert tracker.update([], 0.5) == []  # not visible this frame
    assert [t.id for t in tracker.update([det(102)], 1.0)] == [1]  # same id returns
    tracker.update([], 3.0)
    assert not tracker.active
    assert [t.id for t in tracker.update([det(102)], 3.1)] == [2]  # a new object


def test_two_objects_keep_separate_ids() -> None:
    tracker = IouTracker(min_hits=1)
    for i in range(5):
        tracks = tracker.update([det(100 + i * 4), det(300 - i * 4)], i * 0.125)
    ids_by_x = sorted((t.box[0], t.id) for t in tracks)
    assert [i for _, i in ids_by_x] == [1, 2]


def test_label_flip_within_a_group_does_not_split_the_track() -> None:
    tracker = IouTracker(min_hits=1)
    tracker.update([det(100, label="backpack")], 0.0)
    tracker.update([det(100, label="handbag")], 0.125)
    tracks = tracker.update([det(100, label="backpack")], 0.25)
    assert [t.id for t in tracks] == [1]
    assert tracks[0].label == "backpack"  # majority label wins


def test_different_classes_never_match() -> None:
    tracker = IouTracker(min_hits=1)
    tracker.update([det(100, label="person")], 0.0)
    tracks = tracker.update([det(100, label="dog")], 0.125)
    assert [t.id for t in tracks] == [2]
