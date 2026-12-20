import unittest

import numpy as np

from deepfake.classifier import ModelMetadata, fake_probability, prepare_pixels
from deepfake.faces import FaceBox
from deepfake.pipeline import DetectionPipeline, classify_probability
from tests.fakes import FakeClassifier, FakeDetector

IMG = np.zeros((80, 120, 3), dtype=np.uint8)


class VerdictTests(unittest.TestCase):
    def test_three_way_decision(self):
        self.assertEqual(classify_probability(0.95, 0.5, 0.1), "fake")
        self.assertEqual(classify_probability(0.05, 0.5, 0.1), "real")
        self.assertEqual(classify_probability(0.55, 0.5, 0.1), "uncertain")
        self.assertEqual(classify_probability(0.60, 0.5, 0.1), "fake")   # band edge is inclusive
        self.assertEqual(classify_probability(0.40, 0.5, 0.1), "real")

    def test_custom_threshold_shifts_the_decision(self):
        self.assertEqual(classify_probability(0.7, 0.8, 0.05), "real")


class LabelOrderTests(unittest.TestCase):
    """Regression: alphabetical folder order made fake=0, but the old code assumed fake=1."""

    def test_default_order_is_identity(self):
        self.assertEqual(fake_probability(np.array([[0.9]]), ("real", "fake")).tolist(), [0.9])

    def test_legacy_order_is_inverted(self):
        out = fake_probability(np.array([[0.9], [0.2]]), ("fake", "real"))
        np.testing.assert_allclose(out, [0.1, 0.8])

    def test_pixel_ranges(self):
        faces = np.full((1, 2, 2, 3), 255, dtype=np.uint8)
        self.assertEqual(prepare_pixels(faces, "0-255").max(), 255.0)
        self.assertEqual(prepare_pixels(faces, "0-1").max(), 1.0)

    def test_metadata_validation(self):
        with self.assertRaises(ValueError):
            ModelMetadata(classes=("cat", "dog"))
        with self.assertRaises(ValueError):
            ModelMetadata(threshold=1.5)
        with self.assertRaises(ValueError):
            ModelMetadata(input_range="0-100")

    def test_metadata_roundtrip_ignores_unknown_keys(self):
        meta = ModelMetadata.from_dict({"threshold": 0.3, "classes": ["fake", "real"], "future_field": 1})
        self.assertEqual((meta.threshold, meta.classes), (0.3, ("fake", "real")))


class PipelineTests(unittest.TestCase):
    def test_no_face(self):
        clf = FakeClassifier()
        out = DetectionPipeline(FakeDetector([]), clf).analyze(IMG)
        self.assertEqual(out["overall"], {"label": "no_face", "fake_probability": None, "faces_found": 0})
        self.assertEqual(clf.batches, [])  # the model is not invoked at all

    def test_boxes_are_normalised(self):
        out = DetectionPipeline(FakeDetector([FaceBox(30, 20, 60, 40)]), FakeClassifier([0.9])).analyze(IMG)
        box = out["faces"][0]["box"]
        self.assertEqual(box, {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5})

    def test_all_faces_are_scored_in_one_batch_and_worst_one_decides(self):
        # The old code ran model.predict per face and returned only the first face.
        clf = FakeClassifier([0.1, 0.95, 0.5])
        det = FakeDetector([FaceBox(0, 0, 40, 40), FaceBox(50, 0, 30, 30), FaceBox(90, 0, 20, 20)])
        out = DetectionPipeline(det, clf).analyze(IMG)
        self.assertEqual(len(clf.batches), 1)
        self.assertEqual(clf.batches[0].shape[0], 3)
        self.assertEqual([f["label"] for f in out["faces"]], ["real", "fake", "uncertain"])
        self.assertEqual(out["overall"]["label"], "fake")
        self.assertEqual(out["overall"]["fake_probability"], 0.95)
        self.assertEqual(out["overall"]["faces_found"], 3)

    def test_faces_sorted_by_size_and_capped(self):
        det = FakeDetector([FaceBox(0, 0, 10, 10), FaceBox(20, 0, 40, 40), FaceBox(70, 0, 20, 20)])
        out = DetectionPipeline(det, FakeClassifier(), max_faces=2).analyze(IMG)
        self.assertEqual(len(out["faces"]), 2)
        self.assertAlmostEqual(out["faces"][0]["box"]["w"], 40 / 120)  # largest first

    def test_crops_use_model_input_size_and_margin(self):
        meta = ModelMetadata(input_size=48, face_margin=0.3)
        clf = FakeClassifier(metadata=meta)
        DetectionPipeline(FakeDetector([FaceBox(30, 20, 40, 40)]), clf).analyze(IMG)
        self.assertEqual(clf.batches[0].shape, (1, 48, 48, 3))

    def test_threshold_override_and_meta(self):
        out = DetectionPipeline(FakeDetector([FaceBox(30, 20, 40, 40)]), FakeClassifier([0.7]), threshold=0.9).analyze(IMG)
        self.assertEqual(out["faces"][0]["label"], "real")
        self.assertEqual(out["meta"]["threshold"], 0.9)
        self.assertEqual(out["meta"]["detector"], "fake")

    def test_result_is_json_serialisable(self):
        import json

        out = DetectionPipeline(FakeDetector([FaceBox(30, 20, 40, 40)]), FakeClassifier([0.7])).analyze(IMG)
        json.dumps(out)  # numpy floats would raise here


if __name__ == "__main__":
    unittest.main()
