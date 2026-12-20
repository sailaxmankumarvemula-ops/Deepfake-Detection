import unittest

import numpy as np

from deepfake.metrics import choose_threshold, summarize


class MetricsTests(unittest.TestCase):
    def test_perfect_separation(self):
        y = [0, 0, 0, 1, 1, 1]
        p = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        t = choose_threshold(y, p)
        self.assertTrue(0.3 < t <= 0.7)
        r = summarize(y, p, t)
        self.assertEqual((r["accuracy"], r["auc"]), (1.0, 1.0))
        self.assertEqual(r["confusion"], {"tn": 3, "fp": 0, "fn": 0, "tp": 3})

    def test_threshold_adapts_to_shifted_scores(self):
        y = [0] * 50 + [1] * 50
        p = np.r_[np.linspace(0.6, 0.75, 50), np.linspace(0.8, 0.99, 50)]  # all above 0.5
        self.assertGreater(choose_threshold(y, p), 0.75)
        self.assertLess(summarize(y, p, 0.5)["accuracy"], 0.6)           # naive 0.5 would be useless
        self.assertEqual(summarize(y, p, choose_threshold(y, p))["accuracy"], 1.0)

    def test_confusion_and_rates(self):
        r = summarize([0, 0, 1, 1], [0.9, 0.1, 0.9, 0.1], 0.5)
        self.assertEqual(r["confusion"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual((r["precision"], r["recall"], r["specificity"]), (0.5, 0.5, 0.5))

    def test_single_class_does_not_crash(self):
        self.assertEqual(choose_threshold([1, 1, 1], [0.2, 0.5, 0.9]), 0.5)
        self.assertIsNone(summarize([1, 1], [0.4, 0.6], 0.5)["auc"])


if __name__ == "__main__":
    unittest.main()
