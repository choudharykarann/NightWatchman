"""Render a replay as a video: the camera view with what the watchman decided underneath.

Used to make the demo in the README. Everything drawn comes from the run
itself: the tracks, the verdicts, the model's own sentence and how long the
model really took. In a replay the clip does not wait for the model, so each
verdict appears at the moment of its trigger with the real checking time
written next to it.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .annotate import AMBER, RED, draw_boxes, draw_zones
from .pipeline import Watcher
from .types import Frame, Track

GREY = (150, 150, 150)
WHITE = (235, 235, 235)
DIM = (150, 140, 130)
BAR = (28, 21, 17)  # the dashboard's panel colour, in BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img: Frame, text: str, x: int, y: int, scale: float, colour: Sequence[int],
          thick: int = 1) -> int:  # fmt: skip
    cv2.putText(img, text, (x, y), FONT, scale, tuple(colour), thick, cv2.LINE_AA)
    return x + cv2.getTextSize(text, FONT, scale, thick)[0][0]


def _clip(text: str, scale: float, width: int) -> str:
    """Cut text to fit ``width`` pixels, on a word boundary."""
    if cv2.getTextSize(text, FONT, scale, 1)[0][0] <= width:
        return text
    words = text.split()
    while words and cv2.getTextSize(" ".join(words) + "...", FONT, scale, 1)[0][0] > width:
        words.pop()
    return " ".join(words) + "..."


class DemoRenderer:
    HOLD_S = 6.0  # how long a verdict stays on screen
    BAR_H = 112

    def __init__(self, watcher: Watcher, path: Path, fps: float, width: int = 960) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("rendering needs ffmpeg on the PATH")
        self.watcher, self.path, self.fps, self.width = watcher, path, fps, width
        self._proc: subprocess.Popen[bytes] | None = None
        self._seen = 0
        self._recent: list[tuple[float, int]] = []  # (video time, index into watcher.events)

    def frame(self, frame: Frame, tracks: list[Track], t: float) -> None:
        events = self.watcher.events
        while self._seen < len(events):
            self._recent.append((t, self._seen))
            self._seen += 1
        current = next(
            ((at, events[i]) for at, i in reversed(self._recent) if t - at <= self.HOLD_S), None
        )

        # For a moment after a verdict the boxes take its colour: red for an
        # alert, grey for a trigger the model turned down.
        colour = AMBER
        if current is not None and t - current[0] <= 2.5:
            colour = GREY if current[1].status == "rejected" else RED
        view = frame.copy()
        draw_zones(view, self.watcher.zones)
        draw_boxes(view, [tr.box for tr in tracks], [f"{tr.label} #{tr.id}" for tr in tracks],
                   colour)  # fmt: skip
        h, w = view.shape[:2]
        height = int(h * self.width / w) // 2 * 2
        view = cv2.resize(view, (self.width, height), interpolation=cv2.INTER_AREA)

        bar = np.full((self.BAR_H, self.width, 3), BAR, dtype=np.uint8)
        stats = self.watcher.stats
        clock = f"{self.watcher._when(t):%H:%M:%S}"
        counters = (
            f"frames {stats.frames}   detector {stats.detector_runs}   "
            f"model calls {stats.model_calls}   alerts {stats.confirmed + stats.unverified}   "
            f"rejected {stats.rejected}"
        )
        size = cv2.getTextSize(counters, FONT, 0.45, 1)[0][0]
        _text(bar, counters, self.width - size - 18, 24, 0.45, DIM)
        x = _text(bar, clock, 18, 26, 0.55, DIM) + 14
        if current is None:
            _text(bar, "WATCHING", x, 26, 0.6, AMBER, 2)
            orders = len(self.watcher.engine.rules)
            _text(bar, f"{orders} standing orders. Nothing to report.", 18, 62, 0.62, WHITE)
        else:
            event = current[1]
            alert = event.status != "rejected"
            label = "ALERT" if alert else "REJECTED BY VISION MODEL"
            if event.kind == "tamper":
                label = "CAMERA TAMPER"
            x = _text(bar, label, x, 26, 0.6, RED if alert else GREY, 2) + 12
            if event.verify_ms:
                _text(bar, f"checked in {event.verify_ms / 1000:.1f}s", x, 26, 0.45, DIM)
            said = event.description or event.trigger
            _text(bar, _clip(said, 0.62, self.width - 36), 18, 62, 0.62, WHITE)
            why = f"Order: {event.order_text}" if alert else f"Why: {event.reason}"
            _text(bar, _clip(why, 0.48, self.width - 36), 18, 92, 0.48, DIM)

        out = np.vstack([view, bar])
        if self._proc is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{out.shape[1]}x{out.shape[0]}", "-r", f"{self.fps:g}", "-i", "-",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(self.path)],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        assert self._proc.stdin is not None
        self._proc.stdin.write(out.tobytes())

    def close(self) -> bool:
        if self._proc is None or self._proc.stdin is None:
            return False
        self._proc.stdin.close()
        return self._proc.wait(timeout=120) == 0
