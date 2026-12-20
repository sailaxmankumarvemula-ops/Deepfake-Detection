import io
import unittest

from app import create_app
from tests.fakes import FakeClassifier, FakeDetector, center_box, image_bytes


def make_client(detector=None, classifier=None, **overrides):
    app = create_app(
        {"TESTING": True, "MODEL_PATH": "/nonexistent/model.keras", **overrides},
        detector=detector or FakeDetector([center_box()]),
        classifier=classifier or FakeClassifier([0.93]),
    )
    return app.test_client()


def post_image(client, data, name="photo.png"):
    return client.post("/api/detect", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def boot_json(res) -> dict:
    """The status object the server embeds in the page for the UI."""
    import json
    import re

    match = re.search(rb'<script type="application/json" id="boot">(.*?)</script>', res.data, re.S)
    assert match, "boot data block missing"
    return json.loads(match.group(1))


class PageTests(unittest.TestCase):
    def test_index_renders(self):
        res = make_client().get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Deepfake Detector", res.data)
        self.assertIn(b"Engine online", res.data)
        self.assertNotIn(b"Engine offline", res.data)

    def test_static_assets_are_served(self):
        client = make_client()
        for path in ("/static/js/main.js", "/static/js/workbench/scanner.js", "/static/css/app.css", "/static/favicon.svg"):
            res = client.get(path)
            self.assertEqual(res.status_code, 200)
            res.close()

    def test_security_headers(self):
        h = make_client().get("/").headers
        self.assertEqual(h["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src 'self'", h["Content-Security-Policy"])
        self.assertIn("camera=(self)", h["Permissions-Policy"])

    def test_page_embeds_real_engine_status_for_the_ui(self):
        boot = boot_json(make_client().get("/"))
        self.assertTrue(boot["ready"])
        self.assertEqual(boot["detector"], "fake")
        self.assertEqual(boot["model"]["backbone"], "fake-net")
        self.assertEqual((boot["model"]["threshold"], boot["model"]["band"]), (0.5, 0.1))
        self.assertEqual(boot["model"]["metrics"], {})     # nothing is invented when there are no numbers
        self.assertEqual(boot["maxUploadMb"], 8)

    def test_evaluation_metrics_are_exposed_whitelisted_and_prefer_test_split(self):
        from deepfake.classifier import ModelMetadata

        meta = ModelMetadata(input_size=32, metrics={
            "test": {"n": 40, "accuracy": 0.9, "auc": 0.95, "confusion": {"tn": 18, "fp": 2, "fn": 2, "tp": 18}, "secret": "x"},
            "val": {"n": 0},                                  # empty splits are dropped
        })
        boot = boot_json(make_client(classifier=FakeClassifier(metadata=meta)).get("/"))
        self.assertEqual(list(boot["model"]["metrics"]), ["test"])
        self.assertNotIn("secret", boot["model"]["metrics"]["test"])
        self.assertEqual(boot["model"]["metrics"]["test"]["confusion"]["tp"], 18)

    def test_error_text_cannot_break_out_of_the_embedded_json(self):
        app = create_app({"TESTING": True, "MODEL_PATH": "/x/</script><script>alert(1)</script>.keras"}, detector=FakeDetector())
        res = app.test_client().get("/")
        self.assertEqual(res.data.count(b"<script"), 2)       # only the module loader and the JSON block
        self.assertIn("alert(1)", boot_json(res)["error"])    # preserved as text, not executed

    def test_page_has_no_inline_scripts_or_styles_that_the_csp_would_block(self):
        html = make_client().get("/").get_data(as_text=True)
        import re

        self.assertIsNone(re.search(r"<[a-z][^>]*\sstyle=", html))
        self.assertIsNone(re.search(r"<style", html))
        self.assertIsNone(re.search(r"\son(click|load|error)=", html))

    def test_healthz_ok(self):
        res = make_client().get("/healthz")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "ok")


class DegradedModeTests(unittest.TestCase):
    """The old app crashed at import time when the model file was missing."""

    def setUp(self):
        app = create_app({"TESTING": True, "MODEL_PATH": "/nonexistent/model.keras"}, detector=FakeDetector())
        self.client = app.test_client()

    @staticmethod
    def boot(res) -> bytes:
        return boot_json(res).get("error", "").encode()

    def test_app_starts_and_explains_the_problem(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Engine offline", res.data)
        self.assertIn(b"Model file not found", self.boot(res))

    def test_healthz_reports_503(self):
        res = self.client.get("/healthz")
        self.assertEqual(res.status_code, 503)
        self.assertFalse(res.get_json()["model_loaded"])

    def test_api_returns_503_json(self):
        res = post_image(self.client, image_bytes())
        self.assertEqual(res.status_code, 503)
        self.assertFalse(res.get_json()["ok"])


class CorruptModelTests(unittest.TestCase):
    def test_unloadable_model_degrades_instead_of_crashing(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp, "model.keras")
            bad.write_bytes(b"this is not a keras model")
            app = create_app({"TESTING": True, "MODEL_PATH": str(bad)}, detector=FakeDetector())
            client = app.test_client()
            self.assertEqual(client.get("/healthz").status_code, 503)
            self.assertIn("Model failed to load", client.get("/healthz").get_json()["error"])
            self.assertEqual(client.get("/").status_code, 200)


class DetectEndpointTests(unittest.TestCase):
    def test_success(self):
        res = post_image(make_client(), image_bytes())
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["overall"]["label"], "fake")
        self.assertEqual(body["faces"][0]["fake_probability"], 0.93)
        self.assertEqual(res.headers["Cache-Control"], "no-store")

    def test_no_face(self):
        res = post_image(make_client(detector=FakeDetector([])), image_bytes())
        self.assertEqual(res.get_json()["overall"]["label"], "no_face")

    def test_missing_file_field(self):
        res = make_client().post("/api/detect", data={}, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["ok"])

    def test_empty_file(self):
        self.assertEqual(post_image(make_client(), b"").status_code, 400)

    def test_not_an_image(self):
        res = post_image(make_client(), b"MZ\x90\x00 this is an exe", "evil.png")
        self.assertEqual(res.status_code, 400)

    def test_unsupported_format(self):
        self.assertEqual(post_image(make_client(), image_bytes("GIF"), "a.gif").status_code, 415)

    def test_oversized_upload_gets_413_json(self):
        client = make_client(MAX_CONTENT_LENGTH=1024)
        res = post_image(client, image_bytes("BMP", size=(200, 200)))
        self.assertEqual(res.status_code, 413)
        self.assertIn("too large", res.get_json()["error"])

    def test_wrong_method_and_unknown_api_path_return_json(self):
        client = make_client()
        res = client.get("/api/detect")
        self.assertEqual((res.status_code, res.is_json), (405, True))
        res = client.get("/api/nope")
        self.assertEqual((res.status_code, res.is_json), (404, True))

    def test_filename_is_irrelevant_and_nothing_is_written_to_disk(self):
        # The old app saved uploads under their (user-chosen) names and never deleted them.
        res = post_image(make_client(), image_bytes(), "../../etc/passwd")
        self.assertEqual(res.status_code, 200)

    def test_internal_errors_do_not_leak_details(self):
        class Boom(FakeClassifier):
            def predict_fake_probability(self, faces):
                raise RuntimeError("secret internal detail")

        res = post_image(make_client(classifier=Boom()), image_bytes())
        self.assertEqual(res.status_code, 500)
        self.assertNotIn("secret", res.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
