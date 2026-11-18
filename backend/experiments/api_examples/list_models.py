"""Print available TAMUS model IDs, one per line."""

import sys

import requests

from scheduling import send_request


def main():
    try:
        models = send_request("/api/models")
        for model in models["data"]:
            print(model["id"])
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
        print(f"Could not list models: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
