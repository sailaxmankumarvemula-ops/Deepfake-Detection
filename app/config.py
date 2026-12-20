"""Configuration, read from environment variables (see README for the full table)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _get(name: str, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid value for {name}: {raw!r}") from exc


def load_config() -> dict:
    return {
        "MODEL_PATH": _get("MODEL_PATH", str(ROOT / "models" / "deepfake_model.keras")),
        "FACE_DETECTOR": _get("FACE_DETECTOR", "auto"),  # auto | yunet | haar | mtcnn
        "MIN_FACE_SIZE": _get("MIN_FACE_SIZE", 48, int),  # pixels
        "MIN_FACE_SCORE": _get("MIN_FACE_SCORE", 0.9, float),  # YuNet / MTCNN confidence cut-off
        "HAAR_MIN_RELATIVE_SIZE": _get("HAAR_MIN_RELATIVE_SIZE", 0.5, float),  # 0 disables the clean-up
        "MAX_FACES": _get("MAX_FACES", 10, int),
        "MAX_IMAGE_SIDE": _get("MAX_IMAGE_SIDE", 1280, int),  # larger images are downscaled
        "MAX_CONTENT_LENGTH": _get("MAX_UPLOAD_MB", 8, int) * 1024 * 1024,
        "UNCERTAIN_BAND": _get("UNCERTAIN_BAND", 0.10, float),
        "THRESHOLD": _get("THRESHOLD", None, float),  # overrides the model's calibrated threshold
        "DEBUG": _get("FLASK_DEBUG", "0") == "1",
    }
