"""Turn raw real/fake images and videos into a face-crop dataset.

    raw/                          data/
      real/  *.jpg *.mp4 ...   ->   train/{real,fake}/*.jpg
      fake/  *.png *.avi ...        val/{real,fake}/*.jpg
                                    test/{real,fake}/*.jpg
                                    prep_config.json

Why this script exists
* Training and serving must see identically cropped faces, so it reuses
  ``deepfake.faces.crop_face`` (the same code the web app runs).
* The train/val/test split is made per *source file*, never per extracted frame.
  Splitting frames randomly puts near-identical frames of one video on both
  sides of the split and inflates validation accuracy.

Usage:  python -m ml.prepare_data --raw raw --out data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from deepfake.faces import FaceBox, FaceDetector, build_detector, crop_face

log = logging.getLogger("prepare_data")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CLASSES = ("real", "fake")


def split_files(files: list[Path], ratios: tuple[float, float, float], seed: int) -> dict[str, list[Path]]:
    """Deterministic shuffle-and-slice, so small classes still get val/test files."""
    files = sorted(files)
    random.Random(seed).shuffle(files)
    n = len(files)
    n_val = round(n * ratios[1])
    n_test = round(n * ratios[2])
    if n >= 3:  # make sure evaluation splits are never empty when ratios are positive
        n_val = max(n_val, 1) if ratios[1] > 0 else 0
        n_test = max(n_test, 1) if ratios[2] > 0 else 0
    n_train = n - n_val - n_test
    return {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}


def read_image(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            return np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        log.warning("Unreadable image %s (%s)", path, exc)
        return None


def iter_video_frames(path: Path, n: int):
    """Yield ``(frame_index, rgb_frame)`` for up to ``n`` evenly spaced frames."""
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return
        for idx in np.linspace(0, total - 1, num=min(n, total), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                yield int(idx), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def detect_scaled(detector: FaceDetector, image: np.ndarray, max_side: int) -> list[FaceBox]:
    """Detect on a downscaled copy (fast) but return boxes in full-resolution coordinates."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
    boxes = [b.scaled(1 / scale) for b in detector.detect(small)]
    return sorted((b for b in (b.clamped(w, h) for b in boxes) if b), key=lambda b: b.area, reverse=True)


def save_crop(crop: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(dest, quality=95)


def prepare(
    raw: Path,
    out: Path,
    detector: FaceDetector | None,
    *,
    size: int = 224,
    margin: float = 0.2,
    frames_per_video: int = 10,
    max_faces: int = 1,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    detect_max_side: int = 1280,
) -> dict:
    """Build the dataset. ``detector=None`` means the images are already face crops."""
    counts: Counter = Counter()
    skipped: Counter = Counter()

    for cls in CLASSES:
        folder = raw / cls
        if not folder.is_dir():
            raise SystemExit(f"Expected folder {folder} (raw data must contain 'real/' and 'fake/').")
        files = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS]
        if not files:
            raise SystemExit(f"No images or videos found in {folder}.")

        for split, split_files_ in split_files(files, ratios, seed).items():
            for path in split_files_:
                rel = path.relative_to(raw).as_posix()
                tag = hashlib.sha1(rel.encode()).hexdigest()[:6]
                stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem)[:40]

                if path.suffix.lower() in VIDEO_EXTS:
                    frames = list(iter_video_frames(path, frames_per_video))
                else:
                    image = read_image(path)
                    frames = [(0, image)] if image is not None else []
                if not frames:
                    skipped[f"{cls}: unreadable"] += 1
                    continue

                for frame_idx, frame in frames:
                    if detector is None:  # already a face crop: centre-square and resize
                        h, w = frame.shape[:2]
                        boxes = [FaceBox(0, 0, w, h)]
                        crops = [crop_face(frame, boxes[0], margin=0.0, size=size)]
                    else:
                        boxes = detect_scaled(detector, frame, detect_max_side)[:max_faces]
                        crops = [crop_face(frame, b, margin=margin, size=size) for b in boxes]
                    crops = [c for c in crops if c is not None]
                    if not crops:
                        skipped[f"{cls}: no face found"] += 1
                        continue
                    for k, crop in enumerate(crops):
                        save_crop(crop, out / split / cls / f"{stem}_{tag}_{frame_idx:05d}_{k}.jpg")
                        counts[(split, cls)] += 1

    summary = {
        "size": size,
        "margin": margin,
        "detector": detector.name if detector else "none (assume-cropped)",
        "frames_per_video": frames_per_video,
        "seed": seed,
        "ratios": list(ratios),
        "counts": {f"{s}/{c}": n for (s, c), n in sorted(counts.items())},
        "skipped": dict(skipped),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "prep_config.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("raw"), help="folder containing real/ and fake/")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=0.2, help="context around the face box (fraction of its size)")
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--max-faces", type=int, default=1, help="faces kept per image/frame (largest first)")
    ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar", "mtcnn"],
                    help="use the same detector the web app uses (run `python -m ml.download_models` first for YuNet)")
    ap.add_argument("--min-score", type=float, default=0.9, help="detector confidence cut-off (YuNet / MTCNN)")
    ap.add_argument("--min-face", type=int, default=64, help="smallest face (px) to keep; tiny faces make poor training data")
    ap.add_argument("--assume-cropped", action="store_true", help="images are already face crops: skip detection")
    ap.add_argument("--split", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if abs(sum(args.split) - 1.0) > 1e-6:
        ap.error("--split ratios must sum to 1")

    detector = None if args.assume_cropped else build_detector(args.detector, args.min_face, args.min_score)
    summary = prepare(
        args.raw, args.out, detector, size=args.size, margin=args.margin,
        frames_per_video=args.frames_per_video, max_faces=args.max_faces,
        ratios=tuple(args.split), seed=args.seed,
    )

    print("\nFace crops written:")
    for key, n in summary["counts"].items():
        print(f"  {key:<12} {n:>7}")
    if summary["skipped"]:
        print("Skipped:", ", ".join(f"{k} x{v}" for k, v in summary["skipped"].items()))
    totals = {c: sum(n for k, n in summary["counts"].items() if k.endswith(f"/{c}")) for c in CLASSES}
    if min(totals.values()) and max(totals.values()) / min(totals.values()) > 3:
        print(f"Warning: classes are imbalanced ({totals}); training will apply class weights.")


if __name__ == "__main__":
    sys.exit(main())
