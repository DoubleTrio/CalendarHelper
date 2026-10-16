import unittest
from datetime import datetime, timezone

from app.ics import build_ics

STAMP = datetime(2026, 10, 14, 15, 0, tzinfo=timezone.utc)


class IcsTests(unittest.TestCase):
    def test_timed_event(self):
        out = build_ics([{"title": "Halloween, Movie Night",
                          "start": datetime(2026, 10, 29, 19), "end": datetime(2026, 10, 29, 22),
                          "location": "Geren (Langford B)"}], STAMP)
        self.assertIn("DTSTART:20261029T190000\r\n", out)
        self.assertIn("DTEND:20261029T220000\r\n", out)
        self.assertIn("SUMMARY:Halloween\\, Movie Night\r\n", out)
        self.assertTrue(out.startswith("BEGIN:VCALENDAR\r\n"))
        self.assertTrue(out.endswith("END:VCALENDAR\r\n"))

    def test_all_day_end_is_exclusive_and_rrule(self):
        out = build_ics([{"title": "Mow", "start": datetime(2026, 10, 16), "all_day": True,
                          "recurrence": "FREQ=WEEKLY;INTERVAL=2"}], STAMP)
        self.assertIn("DTSTART;VALUE=DATE:20261016\r\n", out)
        self.assertIn("DTEND;VALUE=DATE:20261017\r\n", out)
        self.assertIn("RRULE:FREQ=WEEKLY;INTERVAL=2\r\n", out)

    def test_lines_fold_at_75_octets(self):
        out = build_ics([{"title": "T", "start": datetime(2026, 10, 14, 9),
                          "description": "é" * 100}], STAMP)
        for line in out.split("\r\n"):
            self.assertLessEqual(len(line.encode("utf-8")), 75)

    def test_missing_start_raises(self):
        with self.assertRaises(ValueError):
            build_ics([{"title": "x", "start": None}], STAMP)


if __name__ == "__main__":
    unittest.main()
