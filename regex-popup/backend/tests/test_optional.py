"""Tests that only run when optional dependencies are installed."""
import unittest
from datetime import date, datetime

from app import normit_adapter


@unittest.skipUnless(normit_adapter.available(), "normit not installed")
class NormitTests(unittest.TestCase):
    def test_weekday_after_matches_stdlib(self):
        # Wed 2026-10-14 -> next Friday is 2026-10-16
        self.assertEqual(normit_adapter.weekday_after(date(2026, 10, 14), 4),
                         date(2026, 10, 16))


try:
    from fastapi.testclient import TestClient
    from app.main import app
    HAVE_API = True
except Exception:  # fastapi / httpx missing
    HAVE_API = False


@unittest.skipUnless(HAVE_API, "fastapi + httpx not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_parse_text(self):
        r = self.client.post("/parse-text", json={
            "text": "call dentist tomorrow at 2", "now": "2026-10-14T10:00:00"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["start"].startswith("2026-10-15T14:00"))

    def test_parse_image_not_built(self):
        r = self.client.post("/parse-image", content=b"x",
                             headers={"content-type": "image/png"})
        self.assertEqual(r.status_code, 501)

    def test_export_ics(self):
        r = self.client.post("/export/ics", json={
            "title": "x", "start": "2026-10-15T14:00:00"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("BEGIN:VEVENT", r.text)


if __name__ == "__main__":
    unittest.main()
