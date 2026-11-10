"""Tests for the flyer-model connection.  Run (from backend/):  python -m unittest test_flyer_integration

They use a FAKE extractor, so they need no trained models and run in a second.
(The ASGI tests need fastapi; the service tests below them need only Pillow/numpy.)
"""
import asyncio
import io
import json
import os
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

os.environ.setdefault("CLIPCAL_SKIP_MODEL", "1")        # never load the real models in tests

import numpy as np
from PIL import Image

import flyer_service

try:
    from main import app
    HAS_APP = True
except ImportError:                                      # fastapi not installed here
    HAS_APP = False


def png_bytes(size=(12, 8), mode="RGB", color=(10, 20, 30)):
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format="PNG")
    return out.getvalue()


def recurrence_none():
    return dict(is_recurring=False, frequency=None, weekday=None, evidence=None, source=None)


class FakeExtractor:
    """returns what the real FlyerExtractor returns (see extraction in Flyer_Classification.py)"""
    def __init__(self, title="Halloween Movie Night", date="10/29/2026", time="7:00 - 10:00", location="Geren (Langford B)", description="", recurrence=None):
        self.out = dict(title=title, date=date, time=time, location=location, description=description,
                        recurrence=recurrence or recurrence_none(), lines=[], dropped=[])
        self.got = None

    def __call__(self, image):
        self.got = image
        return dict(self.out)


class Boom:
    def __call__(self, image):
        raise RuntimeError("model exploded")


def ctx(reference="2026-11-05T20:00:00Z", tz="America/Chicago"):
    return SimpleNamespace(referenceTime=datetime.fromisoformat(reference.replace("Z", "+00:00")), timeZone=tz)


class ServiceTests(unittest.TestCase):
    def test_rgba_png_is_flattened_on_white(self):
        arr = flyer_service.decode_rgb(png_bytes((6, 4), "RGBA", (255, 0, 0, 0)))      # fully transparent red
        self.assertEqual(arr.shape, (4, 6, 3))
        self.assertTrue((arr == 255).all())

    def test_exif_rotation_is_applied(self):
        exif = Image.Exif()
        exif[0x0112] = 6                                                                  # "rotate 90 to display"
        out = io.BytesIO()
        Image.new("RGB", (12, 8)).save(out, format="JPEG", exif=exif)
        self.assertEqual(flyer_service.decode_rgb(out.getvalue()).shape, (12, 8, 3))

    def test_reference_date_is_the_users_local_date(self):
        self.assertEqual(str(flyer_service.reference_date(ctx("2027-01-01T05:30:00Z", "America/Chicago"))), "2026-12-31")
        self.assertEqual(str(flyer_service.reference_date(ctx("2027-01-01T05:30:00Z", "Asia/Tokyo"))), "2027-01-01")

    def test_extract_event_shape(self):
        fake = FakeExtractor()
        event = flyer_service.extract_event(fake, png_bytes(), ctx())
        self.assertEqual(fake.got.dtype, np.uint8)
        self.assertEqual(set(event), {"title", "date", "time", "location", "description", "recurrence", "calendar", "timeZone"})
        cal = event["calendar"]
        self.assertEqual((cal["start_date"], cal["start_time"], cal["end_time"]), ("2026-10-29", "19:00", "22:00"))
        self.assertEqual(event["timeZone"], "America/Chicago")
        json.dumps(event)                                                                  # must be JSON-serialisable

    def test_year_comes_from_the_users_clock_not_the_servers(self):
        # 05:30 UTC on Jan 1 is still Dec 31 in Chicago: "Dec 31" means THIS Dec 31, not next year's
        event = flyer_service.extract_event(FakeExtractor(date="Dec 31", time="8 PM"), png_bytes(), ctx("2027-01-01T05:30:00Z", "America/Chicago"))
        self.assertEqual(event["calendar"]["start_date"], "2026-12-31")

    def test_repeating_event_and_default_one_hour(self):
        rec = dict(is_recurring=True, frequency="weekly", weekday="Thursday", evidence="Thursdays", source="date")
        event = flyer_service.extract_event(FakeExtractor(date="Thursdays", time="6 PM", recurrence=rec), png_bytes(), ctx())
        cal = event["calendar"]
        self.assertEqual((cal["start_time"], cal["end_time"], cal["end_time_guessed"]), ("18:00", "19:00", True))
        self.assertEqual(cal["rrule"], "FREQ=WEEKLY;BYDAY=TH")


async def upload(data, context=None):
    """POST /image straight into the ASGI app (same approach as test_images.py)"""
    boundary = "test-flyer-boundary"
    context = context or {"referenceTime": "2026-11-05T20:00:00Z", "timeZone": "America/Chicago"}
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="flyer.png"\r\n'
            f'Content-Type: image/png\r\n\r\n').encode() + data + b"\r\n"
    for name, value in context.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    body += f"--{boundary}--\r\n".encode()
    messages = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/image",
             "raw_path": b"/image", "query_string": b"", "root_path": "",
             "headers": [(b"content-type", f"multipart/form-data; boundary={boundary}".encode())],
             "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 1234)}
    await app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))


@unittest.skipUnless(HAS_APP, "fastapi is not installed")
class EndpointTests(unittest.TestCase):
    def setUp(self):
        self._saved = getattr(app.state, "extractor", None)

    def tearDown(self):
        app.state.extractor = self._saved

    def test_event_is_returned(self):
        app.state.extractor = FakeExtractor()
        status, result = asyncio.run(upload(png_bytes()))
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "received")                                    # the old keys are still there
        self.assertEqual(result["event"]["calendar"]["start_date"], "2026-10-29")
        self.assertEqual(result["event"]["title"], "Halloween Movie Night")

    def test_users_time_zone_decides_the_year(self):
        app.state.extractor = FakeExtractor(date="Dec 31", time="8 PM")
        status, result = asyncio.run(upload(png_bytes(), {"referenceTime": "2027-01-01T05:30:00Z", "timeZone": "America/Chicago"}))
        self.assertEqual(status, 200)
        self.assertEqual(result["event"]["calendar"]["start_date"], "2026-12-31")

    def test_model_failure_is_a_clean_500(self):
        app.state.extractor = Boom()
        status, result = asyncio.run(upload(png_bytes()))
        self.assertEqual(status, 500)
        self.assertNotIn("exploded", json.dumps(result))                                  # no internals leaked

    def test_without_models_the_old_response_is_unchanged(self):
        app.state.extractor = None
        status, result = asyncio.run(upload(png_bytes()))
        self.assertEqual(status, 200)
        self.assertNotIn("event", result)


if __name__ == "__main__":
    unittest.main()
