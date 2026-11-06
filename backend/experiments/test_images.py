"""Run: python -m unittest experiments.test_images (from backend/)."""
import asyncio
import contextlib
import io
import json
import unittest

from PIL import Image

from main import app
from commands import MAX_IMAGE_BYTES


def image_bytes(format="PNG", size=(12, 8)):
    output = io.BytesIO()
    Image.new("RGB", size).save(output, format=format)
    return output.getvalue()


async def upload(data, filename="attachment.png", content_type="image/png", context=None):
    boundary = "test-image-boundary"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f'Content-Type: {content_type}\r\n\r\n'
    ).encode() + data + f'\r\n--{boundary}--\r\n'.encode()
    if context is None:
        context = {"referenceTime": "2026-11-05T20:00:00Z", "timeZone": "America/Chicago"}
    closing = f'--{boundary}--\r\n'.encode()
    body = body[:-len(closing)]
    for name, value in context.items():
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f'{value}\r\n'
        ).encode()
    body += closing
    messages = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/image", "raw_path": b"/image",
        "query_string": b"", "root_path": "",
        "headers": [(b"content-type", f"multipart/form-data; boundary={boundary}".encode())],
        "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 1234),
    }
    await app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))


class ImageUploadTests(unittest.TestCase):
    def test_supported_images_are_decoded_and_logged(self):
        for format in ["PNG", "JPEG", "WEBP"]:
            with self.subTest(format=format):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status, result = asyncio.run(upload(image_bytes(format)))
                self.assertEqual(status, 200)
                self.assertEqual(result["format"], format)
                self.assertEqual((result["width"], result["height"]), (12, 8))
                self.assertIn("Image received", output.getvalue())

    def test_image_context_is_received_and_logged(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status, _ = asyncio.run(upload(image_bytes()))
        self.assertEqual(status, 200)
        self.assertIn("2026-11-05T20:00:00+00:00", output.getvalue())
        self.assertIn("America/Chicago", output.getvalue())

    def test_invalid_or_missing_context_returns_422(self):
        for context in [
            {},
            {"referenceTime": "2026-11-05T20:00:00Z"},
            {"referenceTime": "2026-11-05T20:00:00", "timeZone": "America/Chicago"},
            {"referenceTime": "not-a-date", "timeZone": "America/Chicago"},
            {"referenceTime": "2026-11-05T20:00:00Z", "timeZone": "not-a-zone"},
        ]:
            with self.subTest(context=context):
                status, result = asyncio.run(upload(image_bytes(), context=context))
                self.assertEqual(status, 422)
                self.assertIn("detail", result)

    def test_fake_image_and_empty_upload(self):
        self.assertEqual(asyncio.run(upload(b"not an image"))[0], 415)
        self.assertEqual(asyncio.run(upload(b""))[0], 400)

    def test_size_and_pixel_limits(self):
        self.assertEqual(asyncio.run(upload(b"x" * (MAX_IMAGE_BYTES + 1)))[0], 413)
        self.assertEqual(asyncio.run(upload(image_bytes(size=(5000, 4001))))[0], 413)

    def test_unsupported_format(self):
        self.assertEqual(asyncio.run(upload(image_bytes("BMP")))[0], 415)

    def test_gif_and_animated_images_are_rejected(self):
        self.assertEqual(asyncio.run(upload(image_bytes("GIF")))[0], 415)
        for format in ["PNG", "WEBP"]:
            with self.subTest(format=format):
                output = io.BytesIO()
                first = Image.new("RGB", (12, 8), "red")
                second = Image.new("RGB", (12, 8), "blue")
                first.save(output, format=format, save_all=True, append_images=[second], duration=100, loop=0)
                status, result = asyncio.run(upload(output.getvalue()))
                self.assertEqual(status, 415)
                self.assertIn("Animated", result["detail"])

    def test_actual_bytes_determine_format(self):
        with contextlib.redirect_stdout(io.StringIO()):
            status, result = asyncio.run(upload(image_bytes(), filename="wrong.txt", content_type="text/plain"))
        self.assertEqual(status, 200)
        self.assertEqual(result["format"], "PNG")

    def test_truncated_image_is_rejected(self):
        self.assertEqual(asyncio.run(upload(image_bytes()[:40]))[0], 415)


if __name__ == "__main__":
    unittest.main()
