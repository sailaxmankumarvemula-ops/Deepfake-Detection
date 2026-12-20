import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deepfake.faces import FaceBox
from ml.prepare_data import iter_video_frames, prepare, split_files
from tests.fakes import FakeDetector


def write_images(folder: Path, n: int, size=(160, 120)):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(folder / f"img{i:03d}.png")


class SplitTests(unittest.TestCase):
    def test_ratios_and_disjointness(self):
        files = [Path(f"f{i}.jpg") for i in range(100)]
        parts = split_files(files, (0.7, 0.15, 0.15), seed=1)
        self.assertEqual([len(parts[k]) for k in ("train", "val", "test")], [70, 15, 15])
        all_files = [f for v in parts.values() for f in v]
        self.assertEqual(len(set(all_files)), 100)

    def test_deterministic_and_seed_dependent(self):
        files = [Path(f"f{i}.jpg") for i in range(30)]
        self.assertEqual(split_files(files, (0.7, 0.15, 0.15), 7), split_files(list(reversed(files)), (0.7, 0.15, 0.15), 7))
        self.assertNotEqual(split_files(files, (0.7, 0.15, 0.15), 7), split_files(files, (0.7, 0.15, 0.15), 8))

    def test_tiny_classes_still_get_eval_files(self):
        parts = split_files([Path(f"f{i}") for i in range(4)], (0.7, 0.15, 0.15), 0)
        self.assertGreaterEqual(len(parts["val"]), 1)
        self.assertGreaterEqual(len(parts["test"]), 1)


class PrepareTests(unittest.TestCase):
    def test_builds_dataset_with_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp, "raw"), Path(tmp, "data")
            write_images(raw / "real", 10)
            write_images(raw / "fake", 10)
            detector = FakeDetector([FaceBox(40, 30, 60, 60)])
            summary = prepare(raw, out, detector, size=64, margin=0.25)

            for split in ("train", "val", "test"):
                for cls in ("real", "fake"):
                    files = list((out / split / cls).glob("*.jpg"))
                    self.assertTrue(files, f"{split}/{cls} is empty")
                    with Image.open(files[0]) as im:
                        self.assertEqual(im.size, (64, 64))
            cfg = json.loads((out / "prep_config.json").read_text())
            self.assertEqual((cfg["margin"], cfg["size"]), (0.25, 64))
            self.assertEqual(sum(summary["counts"].values()), 20)

    def test_images_without_faces_are_skipped_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp, "raw"), Path(tmp, "data")
            write_images(raw / "real", 5)
            write_images(raw / "fake", 5)
            summary = prepare(raw, out, FakeDetector([]), size=32)
            self.assertEqual(summary["counts"], {})
            self.assertEqual(summary["skipped"]["real: no face found"], 5)

    def test_assume_cropped_skips_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp, "raw"), Path(tmp, "data")
            write_images(raw / "real", 6, size=(100, 100))
            write_images(raw / "fake", 6, size=(100, 100))
            summary = prepare(raw, out, None, size=48)
            self.assertEqual(sum(summary["counts"].values()), 12)

    def test_frames_of_one_video_never_straddle_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp, "raw"), Path(tmp, "data")
            for cls in ("real", "fake"):
                (raw / cls).mkdir(parents=True)
                for v in range(6):
                    self._write_video(raw / cls / f"vid{v}.avi")
            if not any((raw / "real").glob("*.avi")) or not list(iter_video_frames(next((raw / "real").glob("*.avi")), 3)):
                self.skipTest("OpenCV build cannot write/read MJPG video here")
            prepare(raw, out, FakeDetector([FaceBox(10, 10, 40, 40)]), size=32, frames_per_video=3)
            owner = {}
            for split in ("train", "val", "test"):
                for f in (out / split).rglob("*.jpg"):
                    vid = "_".join(f.stem.split("_")[:-2])  # strip frame index + face index
                    owner.setdefault((f.parent.name, vid), set()).add(split)
            self.assertTrue(owner)
            self.assertTrue(all(len(s) == 1 for s in owner.values()), owner)

    @staticmethod
    def _write_video(path: Path):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 96))
        for i in range(12):
            writer.write(np.full((96, 96, 3), i * 20, dtype=np.uint8))
        writer.release()


if __name__ == "__main__":
    unittest.main()
