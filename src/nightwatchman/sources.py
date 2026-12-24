"""Frame sources: video files (deterministic) and live cameras (latest-frame)."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Timed:
    frame: Frame
    t: float  # seconds since the source started


def is_live(source: str) -> bool:
    return source.isdigit() or "://" in source


def open_source(source: str, *, fps: float = 8.0, realtime: bool = False) -> Iterator[Timed]:
    """Open a webcam index ("0"), a stream URL, or a video file path."""
    if is_live(source):
        return _live(source, fps)
    return _file(source, fps, realtime)


def _file(path: str, fps: float, realtime: bool) -> Iterator[Timed]:
    """Yield every k-th frame of a file, timed by frame index.

    Timing comes from the frame index, not the wall clock, so the same clip
    always produces the same events. That is what makes replay tests possible.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not 1.0 <= native <= 240.0:
        native = 25.0
    stride = max(1, round(native / fps))
    started = time.monotonic()
    index = 0
    try:
        while True:
            if index % stride:
                if not cap.grab():
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                t = index / native
                if realtime:
                    time.sleep(max(0.0, t - (time.monotonic() - started)))
                yield Timed(frame, t)
            index += 1
    finally:
        cap.release()


def _live(source: str, fps: float) -> Iterator[Timed]:
    """Yield the newest frame at most ``fps`` times a second.

    A reader thread keeps draining the camera so that slow processing drops
    frames instead of falling further and further behind real time.
    """
    target: Any = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(target)
    if not cap.isOpened():
        raise ConnectionError(f"Cannot open camera or stream: {source}")

    latest: list[Frame | None] = [None]
    lock = threading.Lock()
    stop = threading.Event()

    def reader() -> None:
        failures = 0
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 50:
                    stop.set()
                time.sleep(0.05)
                continue
            failures = 0
            with lock:
                latest[0] = frame

    thread = threading.Thread(target=reader, name="nwm-reader", daemon=True)
    thread.start()
    started = time.monotonic()
    interval = 1.0 / fps
    try:
        while not stop.is_set():
            tick = time.monotonic()
            with lock:
                frame, latest[0] = latest[0], None
            if frame is not None:
                yield Timed(frame, tick - started)
            time.sleep(max(0.0, interval - (time.monotonic() - tick)))
    finally:
        stop.set()
        thread.join(timeout=2.0)
        cap.release()
