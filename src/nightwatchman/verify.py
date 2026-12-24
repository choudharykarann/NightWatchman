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
from pydantic import BaseModel, Field, ValidationError

from . import senses
from .geometry import Box
from .llm import LLM, LLMError
from .orders.schema import Rule
from .types import Frame

Status = Literal["confirmed", "rejected", "unverified"]
SecondLook = Literal["none", "agreed", "overturned"]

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

The same order as a yes/no question: {question}
The standing order is what counts. If the question leaves out a detail the
order has (a colour, an item of clothing, an action), judge by the order.

Fill in, in this order:
- description: ONE short sentence, at most 25 words, telling the owner what is
  happening, the way a guard would say it on the radio. Include what matters:
  who or what, clothing or colour, where. Do not mention frames, outlines, the
  camera or the detector. Do not guess who anyone is.
- reason: one short sentence explaining your verdict.
- verdict: "confirm" only if the frames clearly show the standing order being
  violated, every detail of it, and the owner should be alerted now; "reject"
  if not, or if the frames do not clearly show it.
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
    second_look: SecondLook = "none"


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


def close_up(frame: Frame, boxes: Sequence[Box], margin: float = 1.8) -> Frame:
    """Crop the frame around the union of the subject boxes, with margin."""
    h, w = frame.shape[:2]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w = max((x2 - x1) * margin / 2, w / 6)
    half_h = max((y2 - y1) * margin / 2, h / 6)
    left, right = int(max(0, cx - half_w)), int(min(w, cx + half_w))
    top, bottom = int(max(0, cy - half_h)), int(min(h, cy + half_h))
    return frame[top:bottom, left:right]


class Verifier:
    def __init__(
        self,
        llm: LLM,
        *,
        max_side: int = 768,
        context_side: int = 448,
        second_look: bool = True,
    ) -> None:
        self.llm = llm
        self.max_side = max_side  # the trigger frame: full detail
        self.context_side = context_side  # earlier frames: enough to show motion
        self.second_look = second_look
        self._replayed_ms = 0

    def verify(
        self, rule: Rule, summary: str, frames: Sequence[Frame], boxes: Sequence[Box] = ()
    ) -> Verification:
        """Check one trigger. ``frames`` are in time order; the last is the trigger moment.

        If the model is unreachable or answers nonsense the result is
        "unverified", and the caller still alerts: a security tool that goes
        silent when its model is down is worse than one that is sometimes noisy.

        A confirmation is checked a second time on different evidence (the
        trigger frame plus a close-up of the subject) before it becomes an
        alert. Small models occasionally narrate an action that is not there;
        asking again with a different view catches the one-off. Rejections are
        not re-checked, so the extra call is only paid on would-be alerts.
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
        if rule.kind == "crossing":
            # Geometry is the rule engine's job and is already decided; a still
            # frame cannot show a path, and the model should not be asked to.
            note += (
                " The detector has already established that the subject crossed the line, "
                "and which way; treat that part as settled. Judge only whether the subject "
                "matches the rest of the order."
            )
        if rule.kind == "sense":
            plugin = senses.get(rule.sense or "")
            if plugin is not None:
                note += " " + plugin.verifier_note

        started = time.perf_counter()
        self._replayed_ms = 0
        try:
            first = self._ask(rule, summary, note, images)
            if first.verdict == "reject" or not boxes or not self.second_look:
                return self._result(first, started)
            note = (
                "You are shown the scene at the moment of the trigger, then a close-up "
                "of the subject from the same moment. Look carefully before answering."
            )
            again = [
                encode_jpeg(frames[-1], self.max_side),
                encode_jpeg(close_up(frames[-1], boxes), self.max_side),
            ]
            second = self._ask(rule, summary, note, again)
        except (LLMError, ValidationError) as exc:
            ms = int((time.perf_counter() - started) * 1000) + self._replayed_ms
            return Verification(
                "unverified", "", f"verifier unavailable: {exc}", 0.0, ms, self.llm.model
            )
        if second.verdict == "confirm":
            first.confidence = min(first.confidence, second.confidence)
            return self._result(first, started, "agreed")
        second.reason = f"Confirmed at first, rejected on a closer look: {second.reason}"
        return self._result(second, started, "overturned")

    def _ask(self, rule: Rule, summary: str, note: str, images: list[bytes]) -> _Verdict:
        prompt = PROMPT.format(
            order=rule.text, summary=summary, frames_note=note, question=rule.question
        )
        answer = self.llm.ask(prompt, VERDICT_SCHEMA, images)
        # A replayed answer arrives instantly; count the time the model really took.
        self._replayed_ms += int(getattr(self.llm, "replayed_ms", 0))
        return _Verdict.model_validate(answer)

    def _result(
        self, verdict: _Verdict, started: float, second_look: SecondLook = "none"
    ) -> Verification:
        return Verification(
            "confirmed" if verdict.verdict == "confirm" else "rejected",
            verdict.description.strip(),
            verdict.reason.strip(),
            verdict.confidence,
            int((time.perf_counter() - started) * 1000) + self._replayed_ms,
            self.llm.model,
            second_look,
        )
