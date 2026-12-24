from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from nightwatchman.pipeline import Watcher
from nightwatchman.sources import Timed, open_source
from nightwatchman.store import Store
from nightwatchman.tamper import Tamper, TamperMonitor

FPS = 8.0


def scene(seed: int, brightness: float = 1.0) -> np.ndarray:
    """A textured fake room: random coloured rectangles on a grey wall."""
    rng = np.random.default_rng(seed)
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    for _ in range(25):
        x, y = int(rng.integers(0, 280)), int(rng.integers(0, 200))
        w, h = int(rng.integers(15, 90)), int(rng.integers(15, 70))
        colour = tuple(int(c) for c in rng.integers(20, 235, 3))
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, -1)
    return np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)


def feed(monitor: TamperMonitor, frames: list[np.ndarray]) -> list[Tamper]:
    out = []
    for i, frame in enumerate(frames):
        alarm = monitor.update(frame, i / FPS)
        if alarm is not None:
            out.append(alarm)
    return out


NORMAL = [scene(1)] * 48  # six seconds of an ordinary view


def test_a_steady_view_raises_nothing() -> None:
    assert feed(TamperMonitor(), NORMAL * 4) == []


def test_covering_the_lens_is_reported_once_within_two_seconds() -> None:
    dark = np.full((240, 320, 3), 6, dtype=np.uint8)
    alarms = feed(TamperMonitor(), NORMAL + [dark] * 80)
    assert [a.kind for a in alarms] == ["covered"]  # one alarm per incident, not one per frame
    assert 1.5 <= alarms[0].t - 6.0 <= 2.0
    assert alarms[0].message == "The camera view went dark or was covered."


def test_smearing_the_lens_is_reported_as_blurred() -> None:
    smeared = cv2.GaussianBlur(scene(1), (0, 0), 12)
    assert [a.kind for a in feed(TamperMonitor(), NORMAL + [smeared] * 40)] == ["blurred"]


def test_turning_the_camera_is_reported_as_moved() -> None:
    assert [a.kind for a in feed(TamperMonitor(), NORMAL + [scene(2)] * 48)] == ["moved"]


def test_a_brief_glitch_is_ignored() -> None:
    dark = np.full((240, 320, 3), 6, dtype=np.uint8)
    assert feed(TamperMonitor(), NORMAL + [dark] * 8 + NORMAL) == []  # one second of black


def test_dusk_falling_slowly_is_not_tampering() -> None:
    # The same room fading to a fifth of its brightness over four minutes.
    fading = [scene(1, 1.0 - 0.8 * i / 1920) for i in range(1920)]
    assert feed(TamperMonitor(), fading) == []


def test_lights_going_out_suddenly_is_reported() -> None:
    assert [a.kind for a in feed(TamperMonitor(), NORMAL + [scene(1, 0.05)] * 40)] == ["covered"]


def test_a_person_walking_through_is_not_tampering() -> None:
    frames = []
    for i in range(96):
        frame = scene(1).copy()
        cv2.rectangle(frame, (i * 3, 60), (i * 3 + 60, 230), (30, 30, 30), -1)
        frames.append(frame)
    assert feed(TamperMonitor(), NORMAL + frames) == []


def test_watcher_turns_tampering_into_an_alert_without_a_model(tmp_path: Path) -> None:
    dark = np.full((240, 320, 3), 6, dtype=np.uint8)
    store = Store(tmp_path / "events.db")
    watcher = Watcher(source="cam", rules=[], zones={}, detector=None, verifier=None,
                      store=store, media_dir=tmp_path)  # fmt: skip
    stats = watcher.run(Timed(f, i / FPS) for i, f in enumerate(NORMAL + [dark] * 40))
    assert stats.tamper == 1 and stats.model_calls == 0
    (event,) = store.list()
    assert (event.kind, event.status) == ("tamper", "confirmed")
    assert event.description == "The camera view went dark or was covered."
    assert event.thumb is not None and (tmp_path / event.thumb).exists()


@pytest.mark.assets
def test_real_clips_raise_no_tamper_alarm_and_simulated_tampering_is_caught(assets: Path) -> None:
    clips = sorted((assets / "data/clips").glob("*"))
    for clip in clips:
        monitor = TamperMonitor()
        alarms = [monitor.update(item.frame, item.t) for item in open_source(str(clip), fps=FPS)]
        assert not any(alarms), f"false tamper alarm on {clip.name}"

    def tampered(change: str) -> Tamper | None:
        monitor = TamperMonitor()
        rng = np.random.default_rng(0)
        for item in open_source(str(assets / "data/clips/worker-zone-detection.mp4"), fps=FPS):
            frame = item.frame
            if item.t >= 6.0 and change == "covered":
                frame = np.clip(rng.normal(12, 3, frame.shape), 0, 255).astype(np.uint8)
            elif item.t >= 6.0:
                frame = cv2.GaussianBlur(frame, (0, 0), 25)
            alarm = monitor.update(frame, item.t)
            if alarm is not None or item.t > 12.0:
                return alarm
        return None

    for change in ("covered", "blurred"):
        alarm = tampered(change)
        assert alarm is not None and alarm.kind == change and alarm.t - 6.0 < 3.5
