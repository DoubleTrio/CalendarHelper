import os
import time
from google import genai
from google.genai import types

print("Initializing client...", flush=True)

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=30000)
)

print("Sending request to Gemini...", flush=True)
start = time.time()

try:
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite", # Using this model is fine for testing for now...
        # Omit thinking_level: older SDK versions reject it before sending a request.
        # The model will use its default thinking settings.
        contents="what is quadradic formula for solving x",
    )

    print(f"Response received in {time.time() - start:.2f}s")
    print(response.text)

except Exception as e:
    print(f"Error after {time.time() - start:.2f}s:")
    print(repr(e))
