"""Model metadata + the Keras-backed classifier used at serving time.

A trained model is accompanied by a JSON "sidecar" (``deepfake_model.json``)
that records everything inference must agree with training on: class order,
input size, pixel range, decision threshold and the face-crop margin. This
removes the silent train/serve mismatches of the original project (inverted
labels, hard-coded thresholds, undocumented preprocessing).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_CLASSES = ("real", "fake")  # sigmoid output = P(class index 1) = P(fake)
INPUT_RANGES = ("0-255", "0-1")


@dataclass
class ModelMetadata:
    classes: tuple[str, str] = DEFAULT_CLASSES
    input_size: int = 224
    input_range: str = "0-255"
    threshold: float = 0.5
    face_margin: float = 0.2
    backbone: str = "unknown"
    trained_at: str | None = None
    metrics: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.classes = tuple(self.classes)  # type: ignore[assignment]
        if sorted(self.classes) != ["fake", "real"]:
            raise ValueError(f"classes must be 'real' and 'fake' in some order, got {self.classes}")
        if self.input_range not in INPUT_RANGES:
            raise ValueError(f"input_range must be one of {INPUT_RANGES}, got {self.input_range!r}")
        if not 0.0 < float(self.threshold) < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {self.threshold}")

    # -- persistence ---------------------------------------------------------------
    @staticmethod
    def sidecar_path(model_path: str | os.PathLike) -> Path:
        return Path(model_path).with_suffix(".json")

    @classmethod
    def from_dict(cls, data: dict) -> "ModelMetadata":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ModelMetadata":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def save(self, path: str | os.PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
            fh.write("\n")


class Classifier(Protocol):
    """What the detection pipeline needs from a model (easy to fake in tests)."""

    metadata: ModelMetadata

    def predict_fake_probability(self, faces: np.ndarray) -> np.ndarray: ...


def prepare_pixels(faces: np.ndarray, input_range: str) -> np.ndarray:
    """uint8 RGB crops (N, H, W, 3) -> float32 in the range the model expects."""
    x = np.asarray(faces, dtype=np.float32)
    return x / 255.0 if input_range == "0-1" else x


def fake_probability(raw_output: np.ndarray, classes: tuple[str, str]) -> np.ndarray:
    """Map the model's single sigmoid output to P(fake), honouring class order."""
    p = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    return p if classes[1] == "fake" else 1.0 - p


class DeepfakeClassifier:
    """Loads a saved Keras model and scores batches of face crops."""

    def __init__(self, model_path: str | os.PathLike):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from tensorflow import keras  # lazy: keeps imports of this module cheap

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        self._model = keras.models.load_model(str(model_path), compile=False)
        self._lock = threading.Lock()  # Keras models are not safe to call concurrently

        sidecar = ModelMetadata.sidecar_path(model_path)
        if sidecar.is_file():
            self.metadata = ModelMetadata.load(sidecar)
        else:
            size = int(self._model.input_shape[1])
            log.warning("No metadata file at %s; assuming defaults (input %dx%d, threshold 0.5).", sidecar, size, size)
            self.metadata = ModelMetadata(input_size=size)

        # Warm-up: builds the graph and fails fast on an input-shape mismatch.
        s = self.metadata.input_size
        self.predict_fake_probability(np.zeros((1, s, s, 3), dtype=np.uint8))

    def predict_fake_probability(self, faces: np.ndarray) -> np.ndarray:
        x = prepare_pixels(faces, self.metadata.input_range)
        with self._lock:
            raw = np.asarray(self._model(x, training=False))
        return fake_probability(raw, self.metadata.classes)
