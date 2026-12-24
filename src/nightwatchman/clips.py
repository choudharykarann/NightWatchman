"""Rolling frame buffer and clip writer.

The buffer keeps the last few seconds as JPEG bytes (about 3 MB, not 60 MB of
raw frames) so that when something triggers there is already footage of the
seconds *before* it: the verifier needs it to judge motion, and the owner
needs it to see what happened.
"""

from __future__ import annotations

import shutil
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


def _shrink(frame: Frame, max_width: int) -> Frame:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)


class FrameBuffer:
    def __init__(self, *, seconds: float = 8.0, fps: float = 5.0, max_width: int = 960) -> None:
        self.seconds = seconds
        self.fps = fps
        self.max_width = max_width
        self._frames: deque[tuple[float, bytes]] = deque()
        self._last_t = -1e9

    def push(self, frame: Frame, t: float) -> bytes | None:
        """Keep this frame if enough time passed. Returns its JPEG when kept."""
        if t - self._last_t < 1.0 / self.fps - 1e-6:
            return None
        ok, buf = cv2.imencode(
            ".jpg", _shrink(frame, self.max_width), [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if not ok:
            return None
        self._last_t = t
        jpeg = buf.tobytes()
        self._frames.append((t, jpeg))
        while self._frames and t - self._frames[0][0] > self.seconds:
            self._frames.popleft()
        return jpeg

    def snapshot(self) -> list[tuple[float, bytes]]:
        """Everything currently buffered as (time, jpeg), oldest first."""
        return list(self._frames)

    def frames_before(self, t: float, offsets: tuple[float, ...]) -> list[Frame]:
        """Decoded frames closest to ``t - offset`` for each offset, oldest first."""
        if not self._frames:
            return []
        picked: list[tuple[float, bytes]] = []
        for offset in sorted(offsets, reverse=True):
            best = min(self._frames, key=lambda item: abs(item[0] - (t - offset)))
            if best not in picked:
                picked.append(best)
        frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in picked]
        return [f for f in frames if f is not None]


def write_clip(frames: list[tuple[float, bytes]], path: Path) -> bool:
    """Encode timed JPEG frames to an H.264 MP4 that browsers and Telegram can play.

    The frame rate is derived from the timestamps so the clip plays at real
    speed whatever rate the buffer actually captured at. Uses the ``ffmpeg``
    binary when present. Without it no clip is written and the event keeps
    only its thumbnail; nothing else depends on the clip.
    """
    ffmpeg = shutil.which("ffmpeg")
    if len(frames) < 2 or ffmpeg is None:
        return False
    span = frames[-1][0] - frames[0][0]
    fps = (len(frames) - 1) / span if span > 0 else 5.0
    jpegs = [jpeg for _, jpeg in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-loglevel", "error", "-y",
        "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "mjpeg", "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 needs even dimensions
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    try:
        result = subprocess.run(command, input=b"".join(jpegs), capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and path.exists()
