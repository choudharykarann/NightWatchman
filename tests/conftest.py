from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nightwatchman.llm import LLMError
from nightwatchman.orders.schema import Rule
from nightwatchman.types import Detection, Track

ROOT = Path(__file__).resolve().parent.parent
NOON = dt.datetime(2026, 1, 1, 12, 0)


class FakeLLM:
    """Stands in for the vision model. Returns canned answers and records calls."""

    model = "fake"

    def __init__(self, *answers: dict[str, Any] | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, int]] = []

    def ask(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes] = ()
    ) -> dict[str, Any]:
        self.calls.append((prompt, len(images)))
        if not self.answers:
            raise LLMError("no canned answer left")
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


CONFIRM = {"description": "A person walks in.", "reason": "Visible.", "verdict": "confirm",
           "confidence": 0.9}  # fmt: skip
REJECT = {"description": "A cat sits on the floor.", "reason": "Not a person.",
          "verdict": "reject", "confidence": 0.8}  # fmt: skip


def make_rule(**overrides: Any) -> Rule:
    fields: dict[str, Any] = {
        "id": "r1", "text": "Alert if anyone is here.", "kind": "presence",
        "objects": ["person"], "min_seconds": 1.0, "question": "Is a person there?",
    }  # fmt: skip
    fields.update(overrides)
    return Rule(**fields)


def make_track(track_id: int, box: tuple[float, float, float, float], label: str = "person",
               t: float = 0.0) -> Track:  # fmt: skip
    track = Track(track_id, box, 0.9, first_seen=t, last_seen=t, hits=5)
    track.labels[label] += 1
    cx, cy = track.center
    track.path.append((t, cx, cy))
    return track


class BlobDetector:
    """Reports a 'person' wherever the frame has a bright blob. No model needed."""

    def __init__(self, label: str = "person") -> None:
        self.label = label
        self.calls = 0

    def __call__(self, image: np.ndarray) -> list[Detection]:
        self.calls += 1
        ys, xs = np.nonzero(image[:, :, 0] > 200)
        if len(xs) == 0:
            return []
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return [Detection(box, 0.9, self.label)]


def blob_frame(x: int | None, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """A black frame with a 40x80 white 'person' whose left edge is at ``x``."""
    w, h = size
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    if x is not None:
        frame[120:200, x : x + 40] = 255
    return frame


@pytest.fixture
def assets() -> Path:
    """Skip unless the detector weights and sample clips have been fetched."""
    if not (ROOT / "models/yolox_s.onnx").exists() or not (ROOT / "data/clips").exists():
        pytest.skip("run `nwm setup --clips` to enable asset tests")
    return ROOT
