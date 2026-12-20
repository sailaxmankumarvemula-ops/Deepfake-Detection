"""Face detection and cropping.

``crop_face`` is used both when building the training set
(``ml/prepare_data.py``) and when serving predictions, so the classifier always
sees crops produced in exactly the same way.

All images in this module are RGB ``uint8`` arrays of shape (H, W, 3).
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceBox:
    """A face rectangle in pixel coordinates (origin top-left)."""

    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def area(self) -> int:
        return self.w * self.h

    def scaled(self, factor: float) -> "FaceBox":
        return FaceBox(
            round(self.x * factor),
            round(self.y * factor),
            max(1, round(self.w * factor)),
            max(1, round(self.h * factor)),
            self.score,
        )

    def clamped(self, width: int, height: int) -> "FaceBox | None":
        """Clip the box to the image. Returns None if nothing is left."""
        x0, y0 = max(0, self.x), max(0, self.y)
        x1, y1 = min(width, self.x + self.w), min(height, self.y + self.h)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        return FaceBox(x0, y0, x1 - x0, y1 - y0, self.score)


class FaceDetector(Protocol):
    name: str

    def detect(self, image_rgb: np.ndarray) -> list[FaceBox]: ...



def _overlap_fraction(a: FaceBox, b: FaceBox) -> float:
    """Intersection area as a fraction of the *smaller* box (so containment counts as full overlap)."""
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    return (ix * iy) / max(1, min(a.area, b.area))


def suppress_false_positives(
    boxes: list[FaceBox], *, min_relative_size: float = 0.5, max_overlap: float = 0.5
) -> list[FaceBox]:
    """Geometric clean-up for noisy detectors such as Haar cascades.

    * Drops boxes much smaller than the largest one (``min_relative_size`` of its side).
      Haar cascades fire on background texture (foliage, brickwork, patterned fabric);
      those hits are almost always far smaller than the real subject.
    * Drops boxes that overlap an already kept, larger box (duplicates / sub-parts).

    The largest box is always kept. Trade-off: in a group photo, faces smaller than
    ``min_relative_size`` x the largest face are discarded. Use YuNet if that matters.
    """
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b.area, reverse=True)
    biggest_side = max(ordered[0].w, ordered[0].h)
    kept: list[FaceBox] = []
    for box in ordered:
        if kept and max(box.w, box.h) < min_relative_size * biggest_side:
            continue
        if any(_overlap_fraction(box, k) > max_overlap for k in kept):
            continue
        kept.append(box)
    return kept

CASCADE_NAME = "haarcascade_frontalface_default.xml"


def haar_cascade_path() -> str | None:
    """Locate the frontal-face cascade: $HAAR_CASCADE_PATH first, then OpenCV's bundled copy."""
    candidates = [os.environ.get("HAAR_CASCADE_PATH")]
    data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if data_dir:
        candidates.append(os.path.join(data_dir, CASCADE_NAME))
    return next((c for c in candidates if c and os.path.isfile(c)), None)


class HaarFaceDetector:
    """OpenCV Haar cascade: dependency-free and fast, but frontal faces only and prone to
    false positives on textured backgrounds (hence the clean-up in ``suppress_false_positives``)."""

    name = "haar"

    def __init__(
        self,
        min_face_size: int = 48,
        scale_factor: float = 1.1,
        min_neighbors: int = 6,
        min_relative_size: float = 0.5,
    ):
        path = haar_cascade_path()
        if path is None:
            raise RuntimeError(
                f"Haar cascade file ({CASCADE_NAME}) not found. OpenCV 5.x wheels no longer bundle it: "
                "install 'opencv-python-headless<5' (as pinned in requirements.txt), or set "
                "HAAR_CASCADE_PATH to the XML file. Better: run `python -m ml.download_models` "
                "and use the YuNet detector, which does not need the cascade file."
            )
        self._cascade = cv2.CascadeClassifier(path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self._min = int(min_face_size)
        self._scale = scale_factor
        self._neighbors = min_neighbors
        self._rel = min_relative_size
        self._lock = threading.Lock()  # cv2 cascades are not documented as thread-safe

    def detect(self, image_rgb: np.ndarray) -> list[FaceBox]:
        gray = cv2.equalizeHist(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY))
        with self._lock:
            rects = self._cascade.detectMultiScale(
                gray,
                scaleFactor=self._scale,
                minNeighbors=self._neighbors,
                minSize=(self._min, self._min),
            )
        boxes = [FaceBox(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]
        return suppress_false_positives(boxes, min_relative_size=self._rel)


YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILENAME
)


def yunet_model_path() -> Path:
    """$YUNET_MODEL_PATH, else ``<project>/models/face_detection_yunet_2023mar.onnx``."""
    override = os.environ.get("YUNET_MODEL_PATH")
    return Path(override) if override else Path(__file__).resolve().parent.parent / "models" / YUNET_FILENAME


class YuNetFaceDetector:
    """YuNet (ships with OpenCV >= 4.8, ~230 KB ONNX model): far more accurate than Haar,
    handles non-frontal and small faces, reports a confidence, runs in real time on CPU.
    Get the model with ``python -m ml.download_models``."""

    name = "yunet"

    def __init__(self, model_path: str | os.PathLike | None = None, min_face_size: int = 48,
                 min_score: float = 0.9, nms_threshold: float = 0.3):
        path = Path(model_path) if model_path else yunet_model_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"YuNet model not found at {path}. Download it with: python -m ml.download_models"
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build has no FaceDetectorYN (need opencv-python >= 4.8).")
        self._net = cv2.FaceDetectorYN.create(str(path), "", (320, 320), min_score, nms_threshold, 5000)
        self._min = int(min_face_size)
        self._min_score = float(min_score)
        self._lock = threading.Lock()  # setInputSize + detect must not interleave

    def detect(self, image_rgb: np.ndarray) -> list[FaceBox]:
        h, w = image_rgb.shape[:2]
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)  # OpenCV's DNN API expects BGR
        with self._lock:
            self._net.setInputSize((w, h))
            _, rows = self._net.detect(bgr)
        if rows is None:
            return []
        boxes: list[FaceBox] = []
        for row in rows:  # [x, y, w, h, 5 x (landmark x, y), score]
            score = float(row[-1])
            box = FaceBox(int(round(row[0])), int(round(row[1])), int(round(row[2])), int(round(row[3])), score)
            box = box.clamped(w, h)
            if box and score >= self._min_score and min(box.w, box.h) >= self._min:
                boxes.append(box)
        return boxes


class MTCNNFaceDetector:
    """MTCNN (``pip install mtcnn``): slower, but finds more non-frontal faces."""

    name = "mtcnn"

    def __init__(self, min_face_size: int = 48, min_score: float = 0.9):
        from mtcnn import MTCNN  # optional dependency, imported lazily

        self._mtcnn = MTCNN()
        self._min = int(min_face_size)
        self._min_conf = min_score
        self._lock = threading.Lock()

    def detect(self, image_rgb: np.ndarray) -> list[FaceBox]:
        with self._lock:
            raw = self._mtcnn.detect_faces(image_rgb)  # expects RGB
        h, w = image_rgb.shape[:2]
        boxes: list[FaceBox] = []
        for item in raw:
            score = float(item.get("confidence", 1.0))
            x, y, bw, bh = item["box"]
            box = FaceBox(int(x), int(y), int(bw), int(bh), score).clamped(w, h)  # MTCNN can return negatives
            if box and score >= self._min_conf and min(box.w, box.h) >= self._min:
                boxes.append(box)
        return boxes


def build_detector(
    name: str = "auto",
    min_face_size: int = 48,
    min_score: float = 0.9,
    haar_min_relative_size: float = 0.5,
) -> FaceDetector:
    """``auto`` = YuNet if its model file is present, otherwise the Haar fallback."""
    name = (name or "auto").lower()
    if name == "yunet":
        return YuNetFaceDetector(None, min_face_size, min_score)
    if name == "haar":
        return HaarFaceDetector(min_face_size, min_relative_size=haar_min_relative_size)
    if name == "mtcnn":
        return MTCNNFaceDetector(min_face_size, min_score)
    if name == "auto":
        path = yunet_model_path()
        if path.is_file():
            try:
                return YuNetFaceDetector(path, min_face_size, min_score)
            except Exception as exc:
                log.warning("YuNet unavailable (%s); falling back to the Haar detector.", exc)
        else:
            log.warning(
                "YuNet model not found at %s: using the less accurate Haar detector. "
                "Run `python -m ml.download_models` for much better face detection.", path)
        return HaarFaceDetector(min_face_size, min_relative_size=haar_min_relative_size)
    raise ValueError(f"Unknown face detector {name!r} (use 'auto', 'yunet', 'haar' or 'mtcnn')")


def crop_face(image: np.ndarray, box: FaceBox, margin: float = 0.2, size: int = 224) -> np.ndarray | None:
    """Square crop around ``box`` with ``margin`` of context on every side.

    The crop is zero-padded where it would leave the image (so the face is never
    stretched) and resized to ``size`` x ``size``. Returns None for degenerate boxes.
    """
    ih, iw = image.shape[:2]
    side = int(round(max(box.w, box.h) * (1 + 2 * margin)))
    if side < 8:
        return None
    x0 = int(round(box.x + box.w / 2 - side / 2))
    y0 = int(round(box.y + box.h / 2 - side / 2))
    x1, y1 = x0 + side, y0 + side

    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(iw, x1), min(ih, y1)
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return None
    crop = image[cy0:cy1, cx0:cx1]
    pad = (cy0 - y0, y1 - cy1, cx0 - x0, x1 - cx1)  # top, bottom, left, right
    if any(pad):
        crop = cv2.copyMakeBorder(crop, *pad, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interpolation)
