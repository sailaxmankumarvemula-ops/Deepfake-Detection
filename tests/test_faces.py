import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from deepfake.faces import (
    FaceBox, HaarFaceDetector, YuNetFaceDetector, build_detector, crop_face, haar_cascade_path,
    suppress_false_positives,
)

# Boxes (px) measured from a real screenshot in which Haar fired on palm leaves behind a portrait.
# The genuine face is ~114 px wide; the three leaf detections are 44, 40 and 26 px wide.
PORTRAIT_FACE = FaceBox(124, 236, 114, 114)
LEAF_HITS = [FaceBox(296, 106, 44, 44), FaceBox(23, 276, 40, 40), FaceBox(98, 289, 26, 26)]


class CropFaceTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((100, 200, 3), 255, dtype=np.uint8)

    def test_output_is_square_and_requested_size(self):
        crop = crop_face(self.img, FaceBox(80, 20, 40, 40), margin=0.25, size=64)
        self.assertEqual(crop.shape, (64, 64, 3))
        self.assertEqual(crop.dtype, np.uint8)

    def test_negative_coordinates_do_not_wrap_around(self):
        # The old code sliced image[y:y+h, x:x+w] with negative x/y (MTCNN does return those),
        # which silently produced wrong or empty crops.
        crop = crop_face(self.img, FaceBox(-20, -10, 60, 60), margin=0.0, size=32)
        self.assertEqual(crop.shape, (32, 32, 3))
        self.assertEqual(crop[0, 0].tolist(), [0, 0, 0])          # padded area, not wrapped pixels
        self.assertEqual(crop[-1, -1].tolist(), [255, 255, 255])  # real image content

    def test_box_overflowing_right_and_bottom_is_padded(self):
        crop = crop_face(self.img, FaceBox(170, 70, 60, 60), margin=0.0, size=32)
        self.assertEqual(crop.shape, (32, 32, 3))
        self.assertEqual(crop[-1, -1].tolist(), [0, 0, 0])

    def test_margin_adds_context(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[40:60, 40:60] = 255  # a white 20x20 face on black
        tight = crop_face(img, FaceBox(40, 40, 20, 20), margin=0.0, size=40)
        loose = crop_face(img, FaceBox(40, 40, 20, 20), margin=0.5, size=40)
        self.assertGreater(tight.mean(), loose.mean())

    def test_degenerate_or_offscreen_boxes_return_none(self):
        self.assertIsNone(crop_face(self.img, FaceBox(10, 10, 2, 2), margin=0.0))
        self.assertIsNone(crop_face(self.img, FaceBox(500, 500, 40, 40)))


class FaceBoxTests(unittest.TestCase):
    def test_clamped(self):
        self.assertEqual(FaceBox(-5, -5, 20, 20).clamped(100, 100), FaceBox(0, 0, 15, 15))
        self.assertIsNone(FaceBox(200, 200, 10, 10).clamped(100, 100))

    def test_scaled(self):
        self.assertEqual(FaceBox(10, 20, 30, 40).scaled(2), FaceBox(20, 40, 60, 80))


class SuppressFalsePositivesTests(unittest.TestCase):
    def test_leaf_detections_from_real_screenshot_are_removed(self):
        kept = suppress_false_positives([*LEAF_HITS, PORTRAIT_FACE])
        self.assertEqual(kept, [PORTRAIT_FACE])

    def test_comparable_faces_in_a_group_are_kept(self):
        group = [FaceBox(10, 10, 100, 100), FaceBox(200, 20, 80, 80), FaceBox(330, 30, 60, 60)]
        self.assertEqual(len(suppress_false_positives(group)), 3)

    def test_overlapping_duplicates_and_sub_boxes_are_merged(self):
        big = FaceBox(100, 100, 100, 100)
        dup = FaceBox(110, 105, 95, 95)       # near-duplicate
        inside = FaceBox(130, 130, 60, 60)    # fully inside the big one
        self.assertEqual(suppress_false_positives([inside, dup, big]), [big])

    def test_threshold_is_adjustable_and_zero_disables_it(self):
        boxes = [PORTRAIT_FACE, LEAF_HITS[0]]
        self.assertEqual(len(suppress_false_positives(boxes, min_relative_size=0.0)), 2)
        self.assertEqual(len(suppress_false_positives(boxes, min_relative_size=0.3)), 2)
        self.assertEqual(len(suppress_false_positives(boxes, min_relative_size=0.5)), 1)

    def test_empty_and_single(self):
        self.assertEqual(suppress_false_positives([]), [])
        self.assertEqual(suppress_false_positives([LEAF_HITS[2]]), [LEAF_HITS[2]])  # largest is always kept


class HaarCleanupIntegrationTests(unittest.TestCase):
    def test_detect_applies_the_cleanup(self):
        rects = np.array([[b.x, b.y, b.w, b.h] for b in [*LEAF_HITS, PORTRAIT_FACE]])
        with tempfile.NamedTemporaryFile(suffix=".xml") as f, \
                mock.patch("deepfake.faces.haar_cascade_path", return_value=f.name), \
                mock.patch("deepfake.faces.cv2.CascadeClassifier") as cascade:
            cascade.return_value.empty.return_value = False
            cascade.return_value.detectMultiScale.return_value = rects
            found = HaarFaceDetector().detect(np.zeros((546, 362, 3), dtype=np.uint8))
        self.assertEqual(found, [PORTRAIT_FACE])


class YuNetAdapterTests(unittest.TestCase):
    """Exercises our adapter around cv2.FaceDetectorYN with the documented output format
    (rows of x, y, w, h, 10 landmark values, score). The ONNX model itself is not run."""

    @staticmethod
    def row(x, y, w, h, score):
        return [x, y, w, h, *([0.0] * 10), score]

    def make(self, rows, **kwargs):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as f, \
                mock.patch.object(cv2, "FaceDetectorYN", create=True) as yn:
            net = yn.create.return_value
            net.detect.return_value = (1 if rows is not None else 0, None if rows is None else np.array(rows, dtype=np.float32))
            detector = YuNetFaceDetector(f.name, **kwargs)
        return detector, net

    def test_parses_scores_clamps_and_filters(self):
        rows = [
            self.row(10, 20, 60, 70, 0.97),     # good
            self.row(300, 300, 80, 80, 0.99),   # entirely outside the image
            self.row(5, 5, 20, 20, 0.99),       # smaller than min_face_size
            self.row(50, 50, 60, 60, 0.50),     # low confidence
            self.row(-10, 10, 80, 80, 0.95),    # sticks out on the left -> clamped
        ]
        detector, _ = self.make(rows, min_face_size=48, min_score=0.9)
        found = detector.detect(np.zeros((150, 200, 3), dtype=np.uint8))
        self.assertEqual([(b.x, b.y, b.w, b.h) for b in found], [(10, 20, 60, 70), (0, 10, 70, 80)])
        self.assertAlmostEqual(found[0].score, 0.97, places=2)

    def test_image_is_converted_to_bgr_and_input_size_set(self):
        detector, net = self.make([self.row(10, 10, 60, 60, 0.99)])
        rgb = np.zeros((150, 200, 3), dtype=np.uint8)
        rgb[0, 0] = (10, 20, 30)
        detector.detect(rgb)
        net.setInputSize.assert_called_with((200, 150))      # (width, height)
        self.assertEqual(net.detect.call_args[0][0][0, 0].tolist(), [30, 20, 10])

    def test_no_faces_returns_empty_list(self):
        detector, _ = self.make(None)
        self.assertEqual(detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)), [])

    def test_missing_model_file_explains_how_to_get_it(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            YuNetFaceDetector("/nonexistent/yunet.onnx")
        self.assertIn("ml.download_models", str(ctx.exception))


class AutoSelectionTests(unittest.TestCase):
    def test_auto_prefers_yunet_when_the_model_file_exists(self):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as f, \
                mock.patch("deepfake.faces.yunet_model_path", return_value=Path(f.name)), \
                mock.patch("deepfake.faces.YuNetFaceDetector") as yunet:
            yunet.return_value.name = "yunet"
            self.assertEqual(build_detector("auto").name, "yunet")

    def test_auto_falls_back_to_haar_and_says_how_to_upgrade(self):
        with mock.patch("deepfake.faces.yunet_model_path", return_value=Path("/nope/yunet.onnx")), \
                mock.patch("deepfake.faces.HaarFaceDetector") as haar, \
                self.assertLogs("deepfake.faces", "WARNING") as logs:
            haar.return_value.name = "haar"
            self.assertEqual(build_detector("auto").name, "haar")
        self.assertIn("ml.download_models", logs.output[0])

    def test_auto_falls_back_when_yunet_fails_to_load(self):
        with tempfile.NamedTemporaryFile(suffix=".onnx") as f, \
                mock.patch("deepfake.faces.yunet_model_path", return_value=Path(f.name)), \
                mock.patch("deepfake.faces.YuNetFaceDetector", side_effect=RuntimeError("bad model")), \
                mock.patch("deepfake.faces.HaarFaceDetector") as haar, \
                self.assertLogs("deepfake.faces", "WARNING"):
            haar.return_value.name = "haar"
            self.assertEqual(build_detector("auto").name, "haar")


class DetectorTests(unittest.TestCase):
    @unittest.skipUnless(haar_cascade_path(), "Haar cascade XML not available in this OpenCV build")
    def test_haar_finds_nothing_in_blank_image(self):
        detector = HaarFaceDetector(min_face_size=32)
        self.assertEqual(detector.detect(np.full((240, 320, 3), 128, dtype=np.uint8)), [])

    @unittest.skipUnless(haar_cascade_path(), "Haar cascade XML not available in this OpenCV build")
    def test_factory_builds_haar(self):
        self.assertEqual(build_detector("haar").name, "haar")

    def test_factory_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            build_detector("nope")

    def test_missing_cascade_gives_actionable_error(self):
        import os
        from unittest import mock

        with mock.patch("deepfake.faces.haar_cascade_path", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                HaarFaceDetector()
        self.assertIn("opencv-python-headless<5", str(ctx.exception))

    def test_cascade_path_env_override(self):
        import os
        import tempfile
        from unittest import mock

        with tempfile.NamedTemporaryFile(suffix=".xml") as f:
            with mock.patch.dict(os.environ, {"HAAR_CASCADE_PATH": f.name}):
                self.assertEqual(haar_cascade_path(), f.name)


if __name__ == "__main__":
    unittest.main()
