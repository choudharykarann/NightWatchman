"""End-to-end tests of the cascade on synthetic video. No model, no weights."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from conftest import CONFIRM, NOON, REJECT, BlobDetector, FakeLLM, blob_frame, make_rule

from nightwatchman.llm import LLMError
from nightwatchman.pipeline import Watcher
from nightwatchman.sources import Timed
from nightwatchman.store import Event, Store
from nightwatchman.verify import Verifier


def walk_through(
    seconds: float = 6.0, fps: float = 8.0, still_tail: float = 0.0
) -> Iterator[Timed]:
    """A 'person' crosses the frame left to right, then the scene is empty."""
    n = int(seconds * fps)
    for i in range(n):
        yield Timed(blob_frame(10 + int(260 * i / n)), i / fps)
    for j in range(int(still_tail * fps)):
        yield Timed(blob_frame(None), (n + j) / fps)


def watcher(llm: FakeLLM | None, **kw: object) -> Watcher:
    defaults: dict[str, object] = {
        "source": "test", "rules": [make_rule()], "zones": {}, "detector": BlobDetector(),
        "verifier": Verifier(llm) if llm else None, "start_time": NOON, "sync": True,
    }  # fmt: skip
    defaults.update(kw)
    return Watcher(**defaults)  # type: ignore[arg-type]


def test_confirmed_trigger_becomes_one_alert(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    alerts: list[Event] = []

    class Catch:
        def notify(self, event: Event, thumb: Path | None) -> None:
            assert thumb is not None and thumb.exists()
            alerts.append(event)

    w = watcher(FakeLLM(CONFIRM), store=store, notifiers=[Catch()], media_dir=tmp_path)
    stats = w.run(walk_through())

    # One trigger, two model calls: the confirmation and its second look.
    assert (stats.triggers, stats.model_calls, stats.confirmed) == (1, 2, 1)
    assert len(alerts) == 1
    event = store.list()[0]
    assert event.status == "confirmed"
    assert event.description == "A person walks in."
    assert event.at.startswith("2026-01-01T12:00:0")  # simulated clock, not wall time
    assert event.trigger.startswith("person for 1s")
    assert (tmp_path / str(event.thumb)).exists()


def test_rejected_trigger_is_logged_but_not_alerted(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    alerts: list[Event] = []

    class Catch:
        def notify(self, event: Event, thumb: Path | None) -> None:
            alerts.append(event)

    stats = watcher(FakeLLM(REJECT), store=store, notifiers=[Catch()]).run(walk_through())
    assert alerts == []
    assert (stats.confirmed, stats.rejected) == (0, 1)
    assert [e.status for e in store.list()] == ["rejected"]  # the audit trail


def test_model_outage_fails_open(tmp_path: Path) -> None:
    alerts: list[Event] = []

    class Catch:
        def notify(self, event: Event, thumb: Path | None) -> None:
            alerts.append(event)

    stats = watcher(FakeLLM(LLMError("ollama down")), notifiers=[Catch()]).run(walk_through())
    assert stats.unverified == 1
    assert [e.status for e in alerts] == ["unverified"]  # still told, and told it is unchecked


def test_no_verifier_configured_also_fails_open() -> None:
    w = watcher(None)
    w.run(walk_through())
    assert [e.status for e in w.events] == ["unverified"]


def test_patrol_all_clear_is_counted_not_stored(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    rule = make_rule(kind="patrol", objects=[], question="Fire?", patrol_every_s=2.0)
    stats = watcher(FakeLLM(REJECT), rules=[rule], store=store, detector=None).run(walk_through())
    assert stats.patrol_clear >= 2
    assert store.list() == []


def test_patrol_confirmation_is_an_alert() -> None:
    rule = make_rule(kind="patrol", objects=[], question="Fire?", patrol_every_s=2.0)
    w = watcher(FakeLLM(CONFIRM), rules=[rule], detector=None)
    stats = w.run(walk_through())
    assert stats.confirmed == 1  # then the rule cools down for the rest of the clip
    assert w.events[0].kind == "patrol"


def test_still_scene_skips_the_detector() -> None:
    detector = BlobDetector()
    w = watcher(FakeLLM(CONFIRM), detector=detector)
    stats = w.run(walk_through(seconds=2.0, still_tail=20.0))
    assert stats.frames == 176
    # 16 moving frames, ~3s while the background model and the lost track settle,
    # then only the 2s heartbeat. Without the gate this would be all 176.
    assert detector.calls < stats.frames / 2


def test_replay_is_deterministic() -> None:
    def run() -> list[tuple[str, str, str]]:
        w = watcher(FakeLLM(CONFIRM))
        w.run(walk_through())
        return [(e.at, e.trigger, e.status) for e in w.events]

    assert run() == run() != []


def test_async_mode_delivers_the_same_alert(tmp_path: Path) -> None:
    store = Store(tmp_path / "events.db")
    w = watcher(FakeLLM(CONFIRM), store=store, media_dir=tmp_path, sync=False)
    stats = w.run(walk_through())  # run() drains the worker before returning
    assert stats.confirmed == 1
    assert [e.status for e in store.list()] == ["confirmed"]


def test_clip_is_written_when_ffmpeg_is_available(tmp_path: Path) -> None:
    import shutil

    import pytest

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    store = Store(tmp_path / "events.db")
    watcher(FakeLLM(CONFIRM), store=store, media_dir=tmp_path).run(walk_through())
    event = store.list()[0]
    assert event.clip == f"clips/event-{event.id}.mp4"
    assert (tmp_path / event.clip).stat().st_size > 1000
