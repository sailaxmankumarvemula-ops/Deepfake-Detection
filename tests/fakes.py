"""Lightweight stand-ins so the web layer can be tested without TensorFlow."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from deepfake.classifier import ModelMetadata
from deepfake.faces import FaceBox


class FakeDetector:
    name = "fake"

    def __init__(self, boxes=None):
        self.boxes = boxes if boxes is not None else []
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return list(self.boxes)


class FakeClassifier:
    """Returns the given probabilities in order, repeating the last one."""

    def __init__(self, probs=(0.9,), metadata=None):
        self.probs = list(probs)
        self.metadata = metadata or ModelMetadata(input_size=32, threshold=0.5, backbone="fake-net")
        self.batches: list[np.ndarray] = []

    def predict_fake_probability(self, faces):
        self.batches.append(faces)
        n = len(faces)
        return np.array([self.probs[min(i, len(self.probs) - 1)] for i in range(n)])


def image_bytes(fmt="PNG", size=(120, 80), color=(200, 120, 90), **save_kwargs) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def center_box(w=120, h=80) -> FaceBox:
    return FaceBox(w // 4, h // 4, w // 2, h // 2, 0.99)
