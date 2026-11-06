import os
import requests

api_key = os.environ["TAMUS_AI_CHAT_API_KEY"]
endpoint = os.environ.get(
    "TAMUS_AI_CHAT_API_ENDPOINT",
    "https://chat-api.tamu.ai",
).rstrip("/")

headers = {"Authorization": f"Bearer {api_key}"}

# List available models.
response = requests.get(
    f"{endpoint}/api/models",
    headers=headers,
    timeout=30,
)
response.raise_for_status()
print(response.json())

# Send a message.
response = requests.post(
    f"{endpoint}/api/chat/completions",
    headers=headers,
    json={
        "model": "protected.gemini-2.5-flash-lite",
        "stream": False,
        "messages": [
            {"role": "user", "content": "Why is the sky blue?"}
        ],
    },
    timeout=60,
)
response.raise_for_status()
print(response.json())