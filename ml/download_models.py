"""Download the YuNet face-detection model (~230 KB) used by FACE_DETECTOR=auto|yunet.

    python -m ml.download_models

The file is saved to models/face_detection_yunet_2023mar.onnx (or $YUNET_MODEL_PATH).
Run it *before* ``ml.prepare_data`` so the training crops and the web app use the same detector.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Callable

from deepfake.faces import YUNET_URL, YuNetFaceDetector, yunet_model_path

MIN_BYTES = 100_000  # the real model is ~230 KB; an HTML error page or a Git-LFS pointer is far smaller


def download(url: str, dest: Path, *, validate: Callable[[Path], object] | None = None, timeout: int = 30) -> Path:
    """Fetch ``url`` into ``dest`` atomically; ``dest`` only appears if every check passed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as fh:
            shutil.copyfileobj(response, fh)
        size = tmp.stat().st_size
        if size < MIN_BYTES:
            raise RuntimeError(f"Downloaded file is only {size} bytes: probably an error page, not the model.")
        if validate is not None:
            validate(tmp)  # raises if the file isn't a loadable model
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=yunet_model_path())
    ap.add_argument("--url", default=YUNET_URL)
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = ap.parse_args(argv)

    if args.dest.is_file() and not args.force:
        print(f"Already present: {args.dest}  (use --force to re-download)")
        return 0
    print(f"Downloading {args.url}\n        to {args.dest} ...")
    try:
        download(args.url, args.dest, validate=lambda p: YuNetFaceDetector(p))
    except Exception as exc:
        print(f"\nDownload failed: {exc}\n"
              "Manual alternative: open the URL above in a browser, save the file, and place it at\n"
              f"  {args.dest}\n", file=sys.stderr)
        return 1
    print("Done. Restart the app: it now uses the YuNet detector (FACE_DETECTOR=auto).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
