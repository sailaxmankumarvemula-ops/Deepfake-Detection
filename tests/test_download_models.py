import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ml import download_models as dm


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def source(self, size: int) -> str:
        path = self.tmp / "source.onnx"
        path.write_bytes(b"x" * size)
        return path.as_uri()   # file:// URL, so no network is needed

    def test_successful_download(self):
        dest = self.tmp / "models" / "yunet.onnx"
        dm.download(self.source(150_000), dest)
        self.assertEqual(dest.stat().st_size, 150_000)
        self.assertEqual(list(dest.parent.glob("*.part")), [])

    def test_tiny_file_is_rejected_and_nothing_is_left_behind(self):
        dest = self.tmp / "yunet.onnx"
        with self.assertRaisesRegex(RuntimeError, "error page"):
            dm.download(self.source(200), dest)
        self.assertFalse(dest.exists())
        self.assertEqual(list(self.tmp.glob("*.part")), [])

    def test_failed_validation_leaves_no_file(self):
        dest = self.tmp / "yunet.onnx"

        def reject(_path):
            raise ValueError("not a model")

        with self.assertRaises(ValueError):
            dm.download(self.source(150_000), dest, validate=reject)
        self.assertFalse(dest.exists())

    def test_main_success_and_skip_if_present(self):
        dest = self.tmp / "yunet.onnx"
        with mock.patch.object(dm, "YuNetFaceDetector"):
            self.assertEqual(dm.main(["--dest", str(dest), "--url", self.source(150_000)]), 0)
        self.assertTrue(dest.exists())
        with mock.patch.object(dm, "download") as download:
            self.assertEqual(dm.main(["--dest", str(dest)]), 0)
            download.assert_not_called()

    def test_main_reports_failure_with_manual_instructions(self):
        dest = self.tmp / "yunet.onnx"
        with mock.patch("sys.stderr") as err:
            code = dm.main(["--dest", str(dest), "--url", (self.tmp / "missing.onnx").as_uri()])
        self.assertEqual(code, 1)
        self.assertIn("Manual alternative", "".join(c.args[0] for c in err.write.call_args_list))
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
