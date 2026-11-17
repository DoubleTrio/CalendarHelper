"""Run from backend/: python -m unittest experiments.test_text."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from main import app, limiter
from models import SchedulingResult


class TextSchedulingTests(unittest.TestCase):
    def setUp(self):
        limiter.reset()
        self.addCleanup(limiter.reset)
        self.client = TestClient(app)
        rows = json.loads((Path(__file__).parent / "TextDataset" / "scheduling.json").read_text())
        self.example = rows[33]
        self.rows = rows

    def request(self):
        return {"text": self.example["text"], **self.example["context"]}

    def completion(self, result):
        return {"choices": [{"message": {"content": json.dumps({"expected": result})}}]}

    def test_returns_validated_schedule_and_original_context_reaches_model(self):
        with patch("scheduling.send_request", return_value=self.completion(self.example["expected"])) as provider:
            response = self.client.post("/text", json=self.request())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.example["expected"])
        sent = json.loads(provider.call_args.args[1]["messages"][1]["content"])
        self.assertEqual(sent["text"], self.example["text"])
        self.assertEqual(sent["context"]["timeZone"], "America/Chicago")
        self.assertIn("derivedReference", sent)
        self.assertNotIn("tags", response.json())

    def test_clarification_is_returned_without_fabricated_events(self):
        result = self.rows[27]["expected"]
        with patch("scheduling.send_request", return_value=self.completion(result)):
            response = self.client.post("/text", json=self.request())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "needs_clarification")
        self.assertEqual(response.json()["events"], [])

    def test_all_answer_keys_pass_response_schema(self):
        for row in self.rows:
            with self.subTest(row=row["id"]):
                SchedulingResult.model_validate(row["expected"])

    def test_invalid_output_and_provider_errors_are_not_leaked(self):
        for error in (ValueError("invalid JSON"), RuntimeError("private provider detail")):
            with self.subTest(error=type(error).__name__), patch("scheduling.send_request", side_effect=error):
                response = self.client.post("/text", json=self.request())
            self.assertEqual(response.status_code, 502)
            self.assertNotIn("private", response.text)
        with patch("scheduling.send_request", return_value=self.completion({"status": "ready", "events": [], "clarifications": []})):
            self.assertEqual(self.client.post("/text", json=self.request()).status_code, 502)

    def test_timeout_returns_504(self):
        with patch("scheduling.send_request", side_effect=requests.Timeout):
            self.assertEqual(self.client.post("/text", json=self.request()).status_code, 504)

    def test_invalid_context_does_not_call_provider(self):
        data = self.request()
        data["referenceTime"] = "2026-11-06T10:00:00"
        with patch("scheduling.send_request") as provider:
            self.assertEqual(self.client.post("/text", json=data).status_code, 422)
            provider.assert_not_called()

    def test_explicit_reminders_survive_endpoint_validation(self):
        for row in self.rows:
            if "explicit_reminders" not in row.get("tags", []):
                continue
            with self.subTest(row=row["id"]), patch("scheduling.send_request", return_value=self.completion(row["expected"])):
                response = self.client.post("/text", json={"text": row["text"], **row["context"]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["events"][0]["reminders"], row["expected"]["events"][0]["reminders"])

    def test_reminder_limits_reject_invalid_model_output(self):
        from models import EventReminders
        from pydantic import ValidationError
        for minutes in (-1, 40321, 1.5, True):
            with self.subTest(minutes=minutes), self.assertRaises(ValidationError):
                EventReminders(useDefault=False, overrides=[{"method": "popup", "minutes": minutes}])
        with self.assertRaises(ValidationError):
            EventReminders(useDefault=False, overrides=[{"method": "popup", "minutes": 30}] * 6)

    def test_default_notification_when_model_omits_reminders(self):
        from copy import deepcopy
        result = deepcopy(self.example["expected"])
        result["events"][0].pop("reminders", None)
        with patch("scheduling.send_request", return_value=self.completion(result)):
            response = self.client.post("/text", json=self.request())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["events"][0]["reminders"], {
            "useDefault": False, "overrides": [{"method": "popup", "minutes": 30}]
        })

    def test_explicit_no_notifications_overrides_default(self):
        from models import EventReminders
        reminder = EventReminders(useDefault=False, overrides=[])
        event = self.example["expected"]["events"][0].copy()
        event["reminders"] = reminder.model_dump()
        result = SchedulingResult(status="ready", events=[event], clarifications=[])
        self.assertEqual(result.events[0].reminders.overrides, [])

    def test_non_scheduling_text_returns_no_events(self):
        for row in self.rows:
            if row['expected']['status'] != 'no_event':
                continue
            with self.subTest(row=row['id']), patch('scheduling.send_request', return_value=self.completion(row['expected'])):
                response = self.client.post('/text', json={'text': row['text'], **row['context']})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['status'], 'no_event')
            self.assertEqual(response.json()['events'], [])

    def test_no_event_cannot_contain_calendar_events(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            SchedulingResult(status='no_event', events=self.example['expected']['events'], clarifications=[])

    def test_event_count_cap_allows_ten_and_rejects_eleven(self):
        from pydantic import ValidationError
        event = self.example["expected"]["events"][0]
        SchedulingResult(status="ready", events=[event] * 10, clarifications=[])
        with self.assertRaises(ValidationError):
            SchedulingResult(status="ready", events=[event] * 11, clarifications=[])
        oversized = {"status": "ready", "events": [event] * 11, "clarifications": []}
        with patch("scheduling.send_request", return_value=self.completion(oversized)):
            response = self.client.post("/text", json=self.request())
        self.assertEqual(response.status_code, 502)

    def test_rate_limit_blocks_before_llm_call_and_is_per_ip(self):
        with patch("scheduling.send_request", return_value=self.completion(self.example["expected"])) as provider:
            for _ in range(10):
                self.assertEqual(self.client.post("/text", json=self.request()).status_code, 200)
            blocked = self.client.post("/text", json=self.request())
            self.assertEqual(blocked.status_code, 429)
            self.assertEqual(provider.call_count, 10)
            other_client = TestClient(app, client=("198.51.100.2", 1234))
            self.assertEqual(other_client.post("/text", json=self.request()).status_code, 200)
            self.assertEqual(provider.call_count, 11)
        preflight = self.client.options("/text", headers={
            "Origin": "moz-extension://11111111-2222-4333-8444-555555555555",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        })
        self.assertEqual(preflight.status_code, 200)
