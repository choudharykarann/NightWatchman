"""Verifier: a vision model looks at the frames and confirms or rejects a trigger.

This is the stage that separates Nightwatchman from "detector + if statement"
projects. The detector says *a person is here*; the verifier answers the
question the owner actually asked (*is that person climbing the fence?*) and
writes one sentence about what it sees.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field, ValidationError

from .geometry import Box
from .llm import LLM, LLMError
from .orders.schema import Rule

Frame = npt.NDArray[np.uint8]
Status = Literal["confirmed", "rejected", "unverified"]

# Property order matters: with constrained decoding the model writes fields in
# this order, so it must describe what it sees before it commits to a verdict.
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["confirm", "reject"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["description", "reason", "verdict", "confidence"],
}

PROMPT = """\
You are a security guard reviewing camera frames to decide whether the owner's
standing order was violated.

Standing order: "{order}"
What the automatic detector reported: {summary}
{frames_note}

Question to answer from the frames: {question}

Fill in, in this order:
- description: ONE short sentence, at most 25 words, telling the owner what is
  happening, the way a guard would say it on the radio. Include what matters:
  who or what, clothing or colour, where. Do not mention frames, outlines, the
  camera or the detector. Do not guess who anyone is.
- reason: one short sentence explaining your verdict.
- verdict: "confirm" if the answer to the question is clearly YES and the owner
  should be alerted now; "reject" if it is NO or the frames do not clearly show it.
- confidence: 0 to 1.
"""


class _Verdict(BaseModel):
    description: str
    reason: str
    verdict: Literal["confirm", "reject"]
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class Verification:
    status: Status
    description: str
    reason: str
    confidence: float
    ms: int
    model: str


def encode_jpeg(frame: Frame, max_side: int = 768, quality: int = 80) -> bytes:
    """Downscale and JPEG-encode a frame for the model (fewer pixels, faster answer)."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def outline(frame: Frame, boxes: Sequence[Box]) -> Frame:
    """Draw the trigger's subject boxes so the model knows what to look at."""
    out = frame.copy()
    thickness = max(2, round(max(frame.shape[:2]) / 400))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 230, 255), thickness)
    return out


class Verifier:
    def __init__(self, llm: LLM, *, max_side: int = 768, context_side: int = 448) -> None:
        self.llm = llm
        self.max_side = max_side  # the trigger frame: full detail
        self.context_side = context_side  # earlier frames: enough to show motion

    def verify(
        self, rule: Rule, summary: str, frames: Sequence[Frame], boxes: Sequence[Box] = ()
    ) -> Verification:
        """Check one trigger. ``frames`` are in time order; the last is the trigger moment.

        If the model is unreachable or answers nonsense the result is
        "unverified", and the caller still alerts: a security tool that goes
        silent when its model is down is worse than one that is sometimes noisy.
        """
        if not frames:
            raise ValueError("verify() needs at least one frame")
        # Image tokens dominate latency and grow with pixel count, so only the
        # trigger frame is sent at full size; earlier frames are context.
        images = [encode_jpeg(f, self.context_side) for f in frames[:-1]]
        images.append(encode_jpeg(outline(frames[-1], boxes), self.max_side))
        if len(images) == 1:
            note = "You are shown one frame."
        else:
            note = f"You are shown {len(images)} frames in time order; the last is the trigger."
        if boxes:
            note += " The subject is outlined in yellow in the last frame."
        prompt = PROMPT.format(
            order=rule.text, summary=summary, frames_note=note, question=rule.question
        )

        started = time.perf_counter()
        try:
            verdict = _Verdict.model_validate(self.llm.ask(prompt, VERDICT_SCHEMA, images))
        except (LLMError, ValidationError) as exc:
            ms = int((time.perf_counter() - started) * 1000)
            return Verification(
                "unverified", "", f"verifier unavailable: {exc}", 0.0, ms, self.llm.model
            )
        ms = int((time.perf_counter() - started) * 1000)
        status: Status = "confirmed" if verdict.verdict == "confirm" else "rejected"
        return Verification(
            status,
            verdict.description.strip(),
            verdict.reason.strip(),
            verdict.confidence,
            ms,
            self.llm.model,
        )
