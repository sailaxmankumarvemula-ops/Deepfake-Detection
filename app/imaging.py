"""Safe decoding of untrusted image uploads (entirely in memory, nothing hits disk)."""
from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 40_000_000  # decompression-bomb guard (hard error at 2x)
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


class ImageError(ValueError):
    """The upload is not an acceptable image. ``status`` is the HTTP status to return."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def load_image_rgb(data: bytes, max_side: int = 1280) -> np.ndarray:
    """Decode bytes into an RGB uint8 array, honouring EXIF rotation.

    Images larger than ``max_side`` on their longest edge are downscaled, which
    bounds detection time for multi-megapixel phone photos.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                fmt = im.format
                if fmt not in ALLOWED_FORMATS:
                    raise ImageError(
                        f"Unsupported image format ({fmt or 'unknown'}). Use JPEG, PNG, WebP or BMP.", 415
                    )
                im = ImageOps.exif_transpose(im)  # phone photos are often stored rotated
                im = im.convert("RGB")
                if max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                return np.array(im, dtype=np.uint8)
    except ImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageError("Image dimensions are too large.", 413) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageError("The file could not be read as an image.") from exc
