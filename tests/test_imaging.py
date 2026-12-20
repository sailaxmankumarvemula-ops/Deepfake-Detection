import io
import unittest

from PIL import Image

from app.imaging import ImageError, load_image_rgb
from tests.fakes import image_bytes


class LoadImageTests(unittest.TestCase):
    def test_png_and_jpeg_decode_to_rgb_uint8(self):
        for fmt in ("PNG", "JPEG", "WEBP", "BMP"):
            arr = load_image_rgb(image_bytes(fmt, size=(40, 30)))
            self.assertEqual(arr.shape, (30, 40, 3), fmt)
            self.assertEqual(arr.dtype.name, "uint8")

    def test_exif_orientation_is_applied(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # "rotate 90 degrees to display" - typical of phone photos
        arr = load_image_rgb(image_bytes("JPEG", size=(40, 20), exif=exif))
        self.assertEqual(arr.shape[:2], (40, 20))  # width and height swapped

    def test_large_images_are_downscaled(self):
        arr = load_image_rgb(image_bytes("PNG", size=(400, 200)), max_side=100)
        self.assertEqual(max(arr.shape[:2]), 100)

    def test_rgba_and_palette_images_are_converted(self):
        buf = io.BytesIO()
        Image.new("RGBA", (10, 10), (1, 2, 3, 128)).save(buf, "PNG")
        self.assertEqual(load_image_rgb(buf.getvalue()).shape, (10, 10, 3))

    def test_garbage_is_rejected(self):
        with self.assertRaises(ImageError) as ctx:
            load_image_rgb(b"definitely not an image")
        self.assertEqual(ctx.exception.status, 400)

    def test_truncated_file_is_rejected(self):
        with self.assertRaises(ImageError):
            load_image_rgb(image_bytes("PNG", size=(200, 200))[:80])

    def test_unsupported_format_gets_415(self):
        with self.assertRaises(ImageError) as ctx:
            load_image_rgb(image_bytes("GIF"))
        self.assertEqual(ctx.exception.status, 415)


if __name__ == "__main__":
    unittest.main()
