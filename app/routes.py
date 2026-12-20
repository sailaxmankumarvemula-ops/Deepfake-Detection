"""HTTP routes: the single-page UI, the JSON detection API and a health check."""
from __future__ import annotations

from flask import Blueprint, Flask, current_app, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from deepfake import __version__

from .imaging import ImageError, load_image_rgb
from .services import Services

bp = Blueprint("main", __name__)


def _services() -> Services:
    return current_app.extensions["deepfake"]


def _error(status: int, message: str):
    return jsonify(ok=False, error=message), status


@bp.get("/")
def index():
    s = _services()
    boot = s.public_status()
    boot["version"] = __version__
    boot["maxUploadMb"] = current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return render_template("index.html", boot=boot)


@bp.get("/healthz")
def healthz():
    s = _services()
    body = {"status": "ok" if s.ready else "unavailable", "model_loaded": s.ready, "detector": s.detector_name}
    if s.error:
        body["error"] = s.error
    return jsonify(body), (200 if s.ready else 503)


@bp.post("/api/detect")
def detect():
    """multipart/form-data with an image in the ``file`` field -> JSON analysis."""
    s = _services()
    if not s.ready:
        return _error(503, s.error or "The model is not loaded.")

    upload = request.files.get("file")
    data = upload.read() if upload else b""
    if not data:
        return _error(400, "No image received. Send it as multipart/form-data in the 'file' field.")

    try:
        image = load_image_rgb(data, max_side=current_app.config["MAX_IMAGE_SIDE"])
    except ImageError as exc:
        return _error(exc.status, str(exc))

    response = jsonify(s.pipeline.analyze(image))
    response.headers["Cache-Control"] = "no-store"  # never cache anything derived from a user's photo
    return response


def register_handlers(app: Flask) -> None:
    @app.errorhandler(Exception)
    def on_error(exc):
        if isinstance(exc, HTTPException):
            status, message = exc.code or 500, exc.description
            if status == 413:
                limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
                message = f"The image is too large (limit {limit} MB)."
        else:
            app.logger.exception("Unhandled error on %s %s", request.method, request.path)
            status, message = 500, "Internal server error."
        if request.path.startswith("/api/"):
            return _error(status, message)
        return (exc if isinstance(exc, HTTPException) else (message, status))

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        return response
