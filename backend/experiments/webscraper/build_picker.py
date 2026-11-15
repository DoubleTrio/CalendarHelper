import argparse
import json
from pathlib import Path


def build_picker(output):
    path = output / "metadata.jsonl"
    records = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    template = (Path(__file__).parent / "review_template.html").read_text()
    payload = json.dumps(records, ensure_ascii=True, indent=2).replace("<", "\\u003c")
    gallery = template.replace("__FLYER_RECORDS__", payload)
    (output / "gallery.html").write_text(gallery)
    return output / "gallery.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gallery")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "collected")
    print(build_picker(parser.parse_args().output))
