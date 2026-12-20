"""Application factory."""
from __future__ import annotations

import logging
import os

from flask import Flask

from deepfake.classifier import Classifier
from deepfake.faces import FaceDetector

from .config import load_config
from .routes import bp, register_handlers
from .services import Services


def create_app(
    overrides: dict | None = None,
    *,
    detector: FaceDetector | None = None,
    classifier: Classifier | None = None,
) -> Flask:
    """Build the app. ``detector``/``classifier`` can be injected (used by the tests)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=os.environ.get("LOG_LEVEL", "INFO"),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

    app = Flask(__name__)
    app.config.update(load_config())
    if overrides:
        app.config.update(overrides)

    app.extensions["deepfake"] = Services.build(app.config, app.logger, detector, classifier)
    app.register_blueprint(bp)
    register_handlers(app)
    return app
