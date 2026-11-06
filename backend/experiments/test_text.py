"""Run from backend/: python -m unittest experiments.test_text."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from main import app
from models import SchedulingResult


class TextSchedulingTests(unittest.TestCase):
    def setUp(self):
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
