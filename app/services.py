"""Builds the long-lived objects (face detector, model, pipeline) once at start-up."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from deepfake.classifier import Classifier, DeepfakeClassifier
from deepfake.faces import FaceDetector, build_detector
from deepfake.pipeline import DetectionPipeline

from .config import ROOT


_METRIC_KEYS = ("n", "accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "auc", "confusion", "threshold")


def _public_metrics(metrics: dict) -> dict:
    """Whitelist of evaluation numbers that are safe and useful to show in the UI."""
    out = {}
    for split in ("test", "val"):
        data = metrics.get(split)
        if isinstance(data, dict) and data.get("n"):
            out[split] = {k: data[k] for k in _METRIC_KEYS if k in data}
    return out


@dataclass
class Services:
    pipeline: DetectionPipeline | None
    error: str | None
    detector_name: str

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def public_status(self) -> dict:
        """JSON-safe description of the running engine, embedded in the page for the UI."""
        status: dict = {"ready": self.ready, "error": self.error, "detector": self.detector_name, "model": None}
        if self.pipeline is not None:
            meta = self.pipeline.classifier.metadata
            status["model"] = {
                "backbone": meta.backbone,
                "inputSize": meta.input_size,
                "faceMargin": meta.face_margin,
                "threshold": self.pipeline.threshold,
                "band": self.pipeline.uncertain_band,
                "trainedAt": meta.trained_at,
                "metrics": _public_metrics(meta.metrics),
            }
        return status

    @classmethod
    def build(
        cls,
        cfg: dict,
        log: logging.Logger,
        detector: FaceDetector | None = None,
        classifier: Classifier | None = None,
    ) -> "Services":
        """Never raises: a missing model or detector puts the app in a degraded
        state that the UI and /healthz report clearly, instead of crashing on import."""
        error: str | None = None

        if detector is None:
            try:
                detector = build_detector(
                    cfg["FACE_DETECTOR"], cfg["MIN_FACE_SIZE"], cfg["MIN_FACE_SCORE"], cfg["HAAR_MIN_RELATIVE_SIZE"]
                )
            except Exception as exc:
                log.exception("Face detector failed to initialise")
                error = f"Face detector failed to initialise: {exc}"

        if classifier is None and error is None:
            path = Path(cfg["MODEL_PATH"])
            shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            if not path.is_file():
                error = (
                    f"Model file not found at {shown}. Train one with `python -m ml.train` "
                    "(see the README) or point MODEL_PATH at an existing .keras file."
                )
                log.error(error)
            else:
                try:
                    classifier = DeepfakeClassifier(path)
                    log.info("Loaded model %s (threshold %.3f)", shown, classifier.metadata.threshold)
                except Exception as exc:
                    log.exception("Model failed to load")
                    error = f"Model failed to load: {exc}"

        if error or detector is None or classifier is None:
            return cls(None, error or "Service is not configured.", getattr(detector, "name", "n/a"))

        pipeline = DetectionPipeline(
            detector,
            classifier,
            max_faces=cfg["MAX_FACES"],
            uncertain_band=cfg["UNCERTAIN_BAND"],
            threshold=cfg["THRESHOLD"],
        )
        return cls(pipeline, None, detector.name)
