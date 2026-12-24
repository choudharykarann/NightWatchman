"""Downloadable assets: detector weights and the sample clips used by the eval.

Nothing here is bundled in the repository. Every file is fetched from its
original publisher and, where a checksum is pinned, verified before use.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    licence: str
    credit: str
    sha256: str = ""


DETECTOR = Asset(
    name="yolox_s.onnx",
    url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
    licence="Apache-2.0",
    credit="Megvii, YOLOX",
    sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
)

_INTEL = "https://github.com/intel-iot-devkit/sample-videos/raw/master"
_INTEL_NAMES = (
    "people-detection",
    "person-bicycle-car-detection",
    "store-aisle-detection",
    "worker-zone-detection",
    "one-by-one-person-detection",
    "car-detection",
    "bottle-detection",
    "face-demographics-walking-and-pause",
    "classroom",
)

CLIPS: tuple[Asset, ...] = (
    *(
        Asset(f"{n}.mp4", f"{_INTEL}/{n}.mp4", "CC BY 4.0", "Intel IoT DevKit sample-videos")
        for n in _INTEL_NAMES
    ),
    Asset(
        "vtest.avi",
        "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi",
        "Apache-2.0 (OpenCV samples)",
        "OpenCV",
    ),
    Asset(
        "house-fire-jlagran.webm",
        "https://upload.wikimedia.org/wikipedia/commons/8/8d/"
        "House_fire_on_Jlagran_Street%2C_Yogyakarta.webm",
        "CC BY-SA 4.0",
        "Wikimedia Commons, 'House fire on Jlagran Street, Yogyakarta'",
    ),
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(asset: Asset, directory: Path) -> tuple[Path, bool]:
    """Download ``asset`` into ``directory`` unless a valid copy is already there.

    Returns the path and whether a download happened. Raises ``ValueError`` if
    the downloaded file does not match its pinned checksum.
    """
    target = directory / asset.name
    if target.exists() and (not asset.sha256 or sha256_of(target) == asset.sha256):
        return target, False
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": "nightwatchman-setup"}
    with httpx.stream(
        "GET", asset.url, follow_redirects=True, timeout=120.0, headers=headers
    ) as response:
        response.raise_for_status()
        with partial.open("wb") as fh:
            for chunk in response.iter_bytes(1 << 16):
                fh.write(chunk)
    if asset.sha256 and sha256_of(partial) != asset.sha256:
        partial.unlink()
        raise ValueError(f"{asset.name}: checksum mismatch, download discarded")
    partial.replace(target)
    return target, True


def fetch_all(
    assets: Sequence[Asset],
    directory: Path,
    *,
    tries: int = 3,
    wait: Callable[[float], None] = time.sleep,
) -> tuple[list[tuple[Asset, Path, bool]], list[tuple[Asset, str]]]:
    """Fetch every asset, retrying each, and never let one failure stop the rest.

    Returns what was fetched (asset, path, whether it was downloaded now) and
    what could not be (asset, last error). Sample clips come from three
    different hosts; one of them timing out should cost one clip, not all the
    clips after it in the list.
    """
    done: list[tuple[Asset, Path, bool]] = []
    failed: list[tuple[Asset, str]] = []
    for asset in assets:
        error = ""
        for attempt in range(tries):
            try:
                path, fetched = fetch(asset, directory)
            except (httpx.HTTPError, ValueError, OSError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < tries:
                    wait(2.0 * 2**attempt)
            else:
                done.append((asset, path, fetched))
                break
        else:
            failed.append((asset, error))
    return done, failed
