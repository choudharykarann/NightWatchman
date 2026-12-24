"""Object detector: YOLOX (Apache-2.0) on ONNX Runtime.

YOLOX was chosen over the more common Ultralytics YOLO because its code and
weights are Apache-2.0; Ultralytics is AGPL-3.0, which would force that licence
onto this whole project. See DESIGN.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from .types import Detection

FloatArray = npt.NDArray[np.float32]

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)  # fmt: skip

_STRIDES = (8, 16, 32)


def letterbox(image: npt.NDArray[np.uint8], size: int) -> tuple[FloatArray, float]:
    """Resize keeping aspect ratio onto a grey square canvas, top-left aligned.

    Returns the CHW float tensor YOLOX expects (BGR, 0-255, no normalisation)
    and the scale factor needed to map boxes back to the original image.
    """
    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(w * ratio), int(h * ratio)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    return tensor, ratio


def decode_grid(raw: FloatArray, size: int) -> FloatArray:
    """Turn YOLOX's per-cell offsets into absolute (cx, cy, w, h) in input pixels."""
    grids: list[FloatArray] = []
    strides: list[FloatArray] = []
    for stride in _STRIDES:
        n = size // stride
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32))
        strides.append(np.full((n * n, 1), stride, dtype=np.float32))
    grid, stride_col = np.concatenate(grids), np.concatenate(strides)
    out = raw.copy()
    out[:, :2] = (out[:, :2] + grid) * stride_col
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride_col
    return out


def nms(boxes: FloatArray, scores: FloatArray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns kept indices, best first."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        overlap = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[overlap <= threshold]
    return keep


class YoloxDetector:
    """Runs a YOLOX ONNX model and returns detections in original-image pixels."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf: float = 0.3,
        nms_iou: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Detector weights not found at {path}. Run `nwm setup` to download them."
            )
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=providers or ["CPUExecutionProvider"]
        )
        inp = self._session.get_inputs()[0]
        self._input_name: str = inp.name
        self._size = int(inp.shape[2])
        self.conf = conf
        self.nms_iou = nms_iou

    def __call__(self, image: npt.NDArray[np.uint8]) -> list[Detection]:
        tensor, ratio = letterbox(image, self._size)
        outputs: list[Any] = self._session.run(None, {self._input_name: tensor[None]})
        pred = decode_grid(outputs[0][0], self._size)

        scores_all = pred[:, 4:5] * pred[:, 5:]
        class_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(scores_all)), class_ids]
        keep = scores >= self.conf
        if not keep.any():
            return []
        pred, scores, class_ids = pred[keep], scores[keep], class_ids[keep]

        boxes = np.empty((len(pred), 4), dtype=np.float32)
        boxes[:, 0] = pred[:, 0] - pred[:, 2] / 2
        boxes[:, 1] = pred[:, 1] - pred[:, 3] / 2
        boxes[:, 2] = pred[:, 0] + pred[:, 2] / 2
        boxes[:, 3] = pred[:, 1] + pred[:, 3] / 2
        boxes /= ratio
        h, w = image.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

        detections: list[Detection] = []
        # Class-aware NMS: boxes of different classes never suppress each other.
        for cid in np.unique(class_ids):
            idx = np.flatnonzero(class_ids == cid)
            for k in nms(boxes[idx], scores[idx], self.nms_iou):
                i = idx[k]
                x1, y1, x2, y2 = (float(v) for v in boxes[i])
                detections.append(
                    Detection((x1, y1, x2, y2), float(scores[i]), COCO_CLASSES[int(cid)])
                )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
