"""Tamper watch: notices when the camera itself can no longer see.

An intruder's first move is often against the camera: a hand or a bag over the
lens, a spray of paint, a shove so it points at a wall. None of that produces
an object for the detector, so it gets its own check. It is classical image
statistics on a thumbnail, costs well under a millisecond, and needs no model,
which matters because it has to work when everything else is blind.

Each check compares the view to its own recent normal, never to a fixed
threshold: a dim car park at night is normal for that camera, a bright office
going black in one second is not. Slow changes (dusk, weather) move the normal
with them and raise nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from .types import Frame

TamperKind = Literal["covered", "blurred", "moved"]

MESSAGES: dict[TamperKind, str] = {
    "covered": "The camera view went dark or was covered.",
    "blurred": "The camera view went out of focus or was smeared.",
    "moved": "The camera appears to have been moved: the scene no longer matches.",
}


@dataclass(frozen=True)
class Tamper:
    kind: TamperKind
    t: float
    detail: str  # the measurement behind it, for the log

    @property
    def message(self) -> str:
        return MESSAGES[self.kind]


class TamperMonitor:
    WARMUP_S = 3.0  # learn what normal looks like before judging
    ADAPT_S = 20.0  # how quickly "normal" follows slow change
    HOLD_S: dict[TamperKind, float] = {"covered": 1.5, "blurred": 3.0, "moved": 4.0}

    def __init__(
        self,
        *,
        width: int = 160,
        covered_ratio: float = 0.3,
        blurred_ratio: float = 0.25,
        moved_below: float = 0.3,
    ) -> None:
        self.width = width
        self.covered_ratio = covered_ratio  # contrast below this share of normal
        self.blurred_ratio = blurred_ratio  # sharpness below this share of normal
        self.moved_below = moved_below  # correlation with the remembered scene
        self._reset()

    def _reset(self) -> None:
        self._started: float | None = None
        self._last_t = 0.0
        self._contrast = 0.0
        self._sharpness = 0.0
        self._scene: npt.NDArray[np.float32] | None = None
        self._pending: dict[TamperKind, float] = {}
        self.last: dict[str, float] = {}  # latest measurements, for tests and tuning

    def update(self, frame: Frame, t: float) -> Tamper | None:
        """Look at one frame. Returns a Tamper the moment one has lasted long enough."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.width, max(1, int(h * self.width / w))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        contrast = float(gray.std())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        # The layout of the scene, coarse enough that people walking through
        # barely change it but a turned camera changes all of it.
        layout = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)

        if self._started is None or self._scene is None:
            self._started, self._last_t = t, t
            self._contrast, self._sharpness, self._scene = contrast, sharpness, layout
            return None
        dt, self._last_t = max(0.0, t - self._last_t), t
        match = _correlation(layout, self._scene)
        self.last = {"contrast": contrast, "sharpness": sharpness, "match": match}

        warm = t - self._started >= self.WARMUP_S
        covered = self._contrast >= 8.0 and contrast < self.covered_ratio * self._contrast
        blurred = (
            not covered
            and self._sharpness >= 20.0
            and sharpness < self.blurred_ratio * self._sharpness
        )
        moved = not covered and not blurred and match < self.moved_below
        state: dict[TamperKind, bool] = {"covered": covered, "blurred": blurred, "moved": moved}

        if not warm or not any(state.values()):
            # Healthy (or still learning): let "normal" drift towards what we see.
            self._pending.clear()
            alpha = 1.0 - math.exp(-dt / self.ADAPT_S) if warm else 0.5
            self._contrast += alpha * (contrast - self._contrast)
            self._sharpness += alpha * (sharpness - self._sharpness)
            self._scene += alpha * (layout - self._scene)
            return None

        for kind, active in state.items():
            if not active:
                self._pending.pop(kind, None)
                continue
            since = self._pending.setdefault(kind, t)
            if t - since >= self.HOLD_S[kind]:
                detail = (
                    f"contrast {contrast:.0f} (normal {self._contrast:.0f}), "
                    f"sharpness {sharpness:.0f} (normal {self._sharpness:.0f}), "
                    f"scene match {match:.2f}, for {t - since:.1f}s"
                )
                self._reset()  # what we see now is the new normal: one alarm per incident
                return Tamper(kind, t, detail)
        return None


def _correlation(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    """Zero-mean normalised correlation: 1 same layout, 0 unrelated. Ignores brightness.

    A view with no structure (a covered lens, a blank wall in the dark) has no
    layout to compare, so it counts as matching: "moved" is only ever claimed
    between two views that each show something.
    """
    if float(a.std()) < 3.0 or float(b.std()) < 3.0:
        return 1.0
    da, db = a - a.mean(), b - b.mean()
    denom = float(np.sqrt((da * da).sum() * (db * db).sum()))
    return float((da * db).sum() / denom) if denom > 1e-6 else 1.0
