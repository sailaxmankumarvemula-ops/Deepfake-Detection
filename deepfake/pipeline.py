"""Detect faces in an image, score each one, and aggregate into a verdict."""
from __future__ import annotations

import time

import numpy as np

from .classifier import Classifier
from .faces import FaceDetector, crop_face

LABELS = ("real", "fake", "uncertain")


def classify_probability(p_fake: float, threshold: float, band: float) -> str:
    """Three-way decision: scores close to the threshold are 'uncertain'."""
    if p_fake >= threshold + band:
        return "fake"
    if p_fake <= threshold - band:
        return "real"
    return "uncertain"


class DetectionPipeline:
    def __init__(
        self,
        detector: FaceDetector,
        classifier: Classifier,
        *,
        max_faces: int = 10,
        uncertain_band: float = 0.10,
        threshold: float | None = None,
    ):
        self.detector = detector
        self.classifier = classifier
        self.max_faces = max_faces
        self.uncertain_band = uncertain_band
        self.threshold = float(threshold if threshold is not None else classifier.metadata.threshold)

    def analyze(self, image: np.ndarray) -> dict:
        """``image`` is RGB uint8 (H, W, 3). Boxes in the result are normalised to 0..1."""
        meta = self.classifier.metadata
        height, width = image.shape[:2]

        t0 = time.perf_counter()
        boxes = [b.clamped(width, height) for b in self.detector.detect(image)]
        boxes = sorted((b for b in boxes if b), key=lambda b: b.area, reverse=True)[: self.max_faces]
        t1 = time.perf_counter()

        kept, crops = [], []
        for box in boxes:
            crop = crop_face(image, box, margin=meta.face_margin, size=meta.input_size)
            if crop is not None:
                kept.append(box)
                crops.append(crop)

        probs = np.zeros(0)
        if crops:  # one batched forward pass for all faces
            probs = np.clip(np.asarray(self.classifier.predict_fake_probability(np.stack(crops)), dtype=float), 0, 1)
        t2 = time.perf_counter()

        faces = [
            {
                "box": {"x": b.x / width, "y": b.y / height, "w": b.w / width, "h": b.h / height},
                "face_score": round(float(b.score), 4),
                "fake_probability": round(float(p), 4),
                "label": classify_probability(float(p), self.threshold, self.uncertain_band),
            }
            for b, p in zip(kept, probs)
        ]

        if faces:
            top = max(f["fake_probability"] for f in faces)  # the most suspicious face decides
            overall = {
                "label": classify_probability(top, self.threshold, self.uncertain_band),
                "fake_probability": top,
                "faces_found": len(faces),
            }
        else:
            overall = {"label": "no_face", "fake_probability": None, "faces_found": 0}

        return {
            "ok": True,
            "image": {"width": width, "height": height},
            "faces": faces,
            "overall": overall,
            "meta": {
                "model": meta.backbone,
                "detector": self.detector.name,
                "threshold": self.threshold,
                "uncertain_band": self.uncertain_band,
                "detect_ms": round((t1 - t0) * 1000, 1),
                "classify_ms": round((t2 - t1) * 1000, 1),
            },
        }
