"""Shared TAMUS scheduling client used by the API and experiments."""

import json
import os
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

from context import EventContext
from models import SchedulingResult
from statuses import SchedulingStatus

BACKEND_DIR = Path(__file__).parent

load_dotenv(BACKEND_DIR / ".env")
SYSTEM_PROMPT = (BACKEND_DIR / "prompts" / "scheduling.txt").read_text()
INPUT_SAFETY_PROMPT = (BACKEND_DIR / "prompts" / "input_safety.txt").read_text()
NO_CLARIFICATIONS_PROMPT = (BACKEND_DIR / "prompts" / "no_clarifications.txt").read_text()
DEFAULT_MODEL = "protected.gemini-3.1-flash-lite"


def send_request(path: str, payload=None):
    api_key = os.environ.get("TAMUS_AI_CHAT_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set TAMUS_AI_CHAT_API_KEY in this terminal first")
    endpoint = os.environ.get("TAMUS_AI_CHAT_API_ENDPOINT", "https://chat-api.tamu.ai").rstrip("/")
    response = requests.request(
        "POST" if payload is not None else "GET",
        f"{endpoint}{path}",
        json=payload,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        timeout=60,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        detail = response.text[:8000].replace(api_key, "[REDACTED]")
        raise RuntimeError(
            f"TAMUS {path} returned HTTP {response.status_code}: {detail or response.reason}"
        ) from error
    return response.json()


def schedule(text: str, context: EventContext, model: str, *, no_clarifications: bool = False) -> dict:
    """Send only text/context, keeping the dataset's answers out of the request."""
    local_reference = context.referenceTime.astimezone(ZoneInfo(context.timeZone))
    derived_reference = {
        "localDateTime": local_reference.isoformat(),
        "localDate": local_reference.date().isoformat(),
        "localTime": local_reference.timetz().isoformat(),
        "localWeekday": local_reference.strftime("%A"),
        "tomorrowDate": (local_reference.date() + timedelta(days=1)).isoformat(),
        "tomorrowAtNoon": (local_reference + timedelta(days=1)).replace(
            hour=12, minute=0, second=0, microsecond=0
        ).isoformat(),
    }
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + (NO_CLARIFICATIONS_PROMPT if no_clarifications else
                "\nACTIVE MODE: clarification questions are ENABLED. For an ambiguous numeric "
                "date such as 03/04/2027, do not assume US formatting from the timezone. "
                "Return needs_clarification, events: [], and ask which date. "
                "The no-clarifications repair policy is NOT active.\n") + "\n" + INPUT_SAFETY_PROMPT},
            {"role": "user", "content": json.dumps({
                "sourceText": text,
                "context": {
                    "referenceTime": context.referenceTime.isoformat(),
                    "timeZone": context.timeZone,
                },
                "derivedReference": derived_reference,
            })},
        ],
    }
    completion = send_request("/api/chat/completions", payload)
    result = json.loads(completion["choices"][0]["message"]["content"])
    expected = SchedulingResult.model_validate(result["expected"]).model_dump(mode="json", exclude_none=True)
    if no_clarifications and (expected["clarifications"] or expected["status"] == SchedulingStatus.NEEDS_CLARIFICATION):
        raise ValueError("Model asked for clarification despite --no-clarifications")
    return {"text": text, "context": context.model_dump(mode="json"),
            "tags": result.get("tags", []), "expected": expected}

