import unittest
from datetime import date, datetime, time

from app.extract import extract_draft
from app.timeparse import parse_when

NOW = datetime(2026, 10, 14, 10, 0)  # Wednesday
TODAY = NOW.date()


def severities(tp_or_draft, field):
    return [f.severity for f in tp_or_draft.flags if f.field == field]


class TextExamples(unittest.TestCase):
    """Examples from the proposal's slide 5."""

    def test_meeting_next_week_monday_at_2(self):
        d = extract_draft("meeting next week on monday at 2", NOW)
        self.assertEqual(d.start, datetime(2026, 10, 19, 14, 0))
        self.assertEqual(d.title, "Meeting")

    def test_at_2_next_week_has_no_day(self):
        d = extract_draft("add a meeting at 2 next week", NOW)
        self.assertIsNone(d.start)
        self.assertTrue(d.needs_confirmation)
        self.assertEqual(d.title, "Meeting")
        tp = parse_when("add a meeting at 2 next week", TODAY)
        self.assertEqual(tp.start, time(14, 0))

    def test_every_two_weeks_starting_friday(self):
        d = extract_draft("mow the garden every two weeks starting this friday", NOW)
        self.assertEqual(d.start.date(), date(2026, 10, 16))
        self.assertTrue(d.all_day)
        self.assertEqual(d.recurrence, "FREQ=WEEKLY;INTERVAL=2")
        self.assertEqual(d.title, "Mow the garden")
        self.assertIn("ask", severities(d, "time"))

    def test_gallery_reminder(self):
        tp = parse_when("Please join us on Wednesday, September 30th from "
                        "3:00 - 5:30 p.m. to celebrate", TODAY)
        self.assertEqual(tp.day, date(2026, 9, 30))
        self.assertEqual((tp.start, tp.end), (time(15, 0), time(17, 30)))


class FlyerExamples(unittest.TestCase):
    def test_grad_talks_year_from_weekday(self):
        tp = parse_when("THURSDAY, OCT 8TH - 7 P.M.", TODAY, prefer_evening=True)
        self.assertEqual(tp.day, date(2026, 10, 8))
        self.assertEqual(tp.start, time(19, 0))
        self.assertIn("ask", severities(tp, "date"))  # already in the past

    def test_halloween_no_meridiem(self):
        tp = parse_when("Halloween Movie Night 10/29/2026 7:00 - 10:00 Geren",
                        TODAY, prefer_evening=True)
        self.assertEqual(tp.day, date(2026, 10, 29))
        self.assertEqual((tp.start, tp.end), (time(19, 0), time(22, 0)))
        self.assertNotIn("ask", severities(tp, "time"))

    def test_halloween_without_flyer_hint_asks(self):
        tp = parse_when("10/29/2026 7:00 - 10:00", TODAY, prefer_evening=False)
        self.assertEqual(tp.start, time(7, 0))
        self.assertIn("ask", severities(tp, "time"))

    def test_portfolio_workshop(self):
        tp = parse_when("Oct 23rd, 2026 1pm–2pm", TODAY)
        self.assertEqual(tp.day, date(2026, 10, 23))
        self.assertEqual((tp.start, tp.end), (time(13, 0), time(14, 0)))

    def test_short_date_with_time(self):
        tp = parse_when("9/29 7:30PM", TODAY)
        self.assertEqual(tp.day, date(2026, 9, 29))
        self.assertEqual(tp.start, time(19, 30))


class Relative(unittest.TestCase):
    def test_tomorrow_at_2(self):
        d = extract_draft("call dentist tomorrow at 2", NOW)
        self.assertEqual(d.start, datetime(2026, 10, 15, 14, 0))
        self.assertEqual(d.title, "Call dentist")

    def test_next_friday_is_ambiguous(self):
        tp = parse_when("lunch next friday", TODAY)
        self.assertEqual(tp.day, date(2026, 10, 23))
        self.assertIn("ask", severities(tp, "date"))

    def test_next_monday_is_not(self):
        tp = parse_when("lunch next monday", TODAY)
        self.assertEqual(tp.day, date(2026, 10, 19))
        self.assertEqual(severities(tp, "date"), [])

    def test_every_monday(self):
        tp = parse_when("standup every monday at 9am", TODAY)
        self.assertEqual(tp.recurrence, "FREQ=WEEKLY;BYDAY=MO")
        self.assertEqual(tp.day, date(2026, 10, 19))
        self.assertEqual(tp.start, time(9, 0))

    def test_location_marker(self):
        d = extract_draft("study group tomorrow at 6pm @ Evans Library", NOW)
        self.assertEqual(d.location, "Evans Library")
        self.assertEqual(d.title, "Study group")


if __name__ == "__main__":
    unittest.main()
