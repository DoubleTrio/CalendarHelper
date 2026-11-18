"""Collect Eventbrite flyer images and page metadata into a local folder.

Examples:
    python collect_flyers.py --city houston --category music --limit 5
    python collect_flyers.py --all --cities houston chicago --per-category 20
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from PIL import Image
from playwright.sync_api import BrowserContext, Page, sync_playwright

Event = dict[str, Any]  # A schema.org Event parsed from JSON-LD
Record = dict[str, Any]  # One row of metadata.jsonl

CITIES: dict[str, str] = {
    "philadelphia": "pa--philadelphia",
    "college-station": "tx--college-station",
    "bryan": "tx--bryan",
    "las-vegas": "nv--las-vegas",
    "chicago": "il--chicago",
    "houston": "tx--houston",
    "jacksonville": "fl--jacksonville",
}
CATEGORIES: list[str] = ["arts", "business", "food-and-drink", "hobbies", "holiday", "dating", "music", "nightlife"]

MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
DATE_PATTERN = re.compile(
    rf"\b{MONTH}\.?\s*\d{{1,2}}(?:st|nd|rd|th)?\b"  # Nov 15, November 15th
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\b"  # 15 Nov
    r"|\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])(?:/\d{2,4})?\b"  # 11/15, 11/15/26 (not 24/7)
    r"|\b\d{1,2}-\d{1,2}-\d{2,4}\b",  # 11-15-2026
    re.IGNORECASE,
)


class Blocked(Exception):
    """Eventbrite refused our request. Stop instead of retrying."""


# --- Page helpers -----------------------------------------------------------

def visit(page: Page, url: str) -> None:
    response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    if response and response.status in (403, 429):
        raise Blocked(f"HTTP {response.status}: {url}")
    if response and response.status >= 400:
        raise RuntimeError(f"HTTP {response.status}: {url}")
    page.wait_for_timeout(1500)  # client-rendered links need a moment


def collect_links(page: Page, limit: int, seen: set[str]) -> list[str]:
    """Return up to `limit` event URLs on the page that we haven't seen yet."""
    links: list[str] = []
    for attempt in range(3):
        if attempt:
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1000)
        for href in page.locator('a[href*="/e/"]').evaluate_all("nodes => nodes.map(a => a.href)"):
            parts = urlsplit(href)
            if parts.hostname not in {"www.eventbrite.com", "eventbrite.com"} or not parts.path.startswith("/e/"):
                continue
            url = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
            if url not in seen and url not in links:
                links.append(url)
        if len(links) >= limit:
            break
    return links[:limit]


# --- Event parsing ----------------------------------------------------------

def find_event(value: Any) -> Event | None:
    """Find an Event in JSON-LD, including arrays and @graph wrappers."""
    if isinstance(value, list):
        return next(filter(None, map(find_event, value)), None)
    if isinstance(value, dict):
        if "Event" in str(value.get("@type")):
            return value
        return find_event(value.get("@graph"))
    return None


def parse_event(script_texts: list[str]) -> Event:
    """Return the first Event found in a list of JSON-LD script bodies."""
    for text in script_texts:
        try:
            event = find_event(json.loads(text))
        except json.JSONDecodeError:
            continue
        if event:
            return event
    return {}


def read_event(context: BrowserContext, page: Page, url: str) -> Event:
    """Try a plain HTTP fetch first, then fall back to the browser."""
    response = context.request.get(url, timeout=30000)
    if response.ok:
        pattern = r"<script\b[^>]*type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>"
        scripts = re.findall(pattern, response.text(), flags=re.IGNORECASE | re.DOTALL)
        event = parse_event(scripts)
        if event:
            return event
    visit(page, url)
    return parse_event(page.locator('script[type="application/ld+json"]').all_text_contents())


def get_image_url(event: Event) -> str | None:
    image = event.get("image")
    if isinstance(image, list):
        image = image[0] if image else None
    if isinstance(image, dict):
        image = image.get("url") or image.get("contentUrl")
    return image


def get_venue_city(event: Event) -> str | None:
    location = event.get("location")
    place = location[0] if isinstance(location, list) and location else location
    address = place.get("address") if isinstance(place, dict) else None
    return address.get("addressLocality") if isinstance(address, dict) else None


# --- Images -----------------------------------------------------------------

def save_image(context: BrowserContext, url: str, output: Path) -> tuple[str, int, int, str]:
    """Download an image. Returns (relative path, width, height, sha256)."""
    response = context.request.get(url, timeout=30000)
    if not response.ok:
        raise RuntimeError(f"Image HTTP {response.status}")
    data = response.body()
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("image over 10 MB")
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format or "")
        image.verify()
    if not extension or min(width, height) < 200:
        raise ValueError("unsupported format or too small")
    digest = hashlib.sha256(data).hexdigest()  # identical bytes share one file
    path = output / "images" / f"{digest}{extension}"
    if not path.exists():
        path.write_bytes(data)
    return path.relative_to(output).as_posix(), width, height, digest


def find_dates_in_image(path: Path) -> list[str]:
    """OCR the image and return date-like strings. Evidence only, not proof."""
    result = subprocess.run(
        ["tesseract", str(path), "stdout", "--psm", "11"],
        capture_output=True, text=True, timeout=30, check=True,
    )
    return list(dict.fromkeys(DATE_PATTERN.findall(result.stdout)))


# --- Collection -------------------------------------------------------------

class Collector:
    def __init__(self, context: BrowserContext, page: Page, args: argparse.Namespace) -> None:
        self.context = context
        self.page = page
        self.args = args
        self.metadata_file: Path = args.output / "metadata.jsonl"
        self.records: list[Record] = self.load_records()
        self.seen: set[str] = {row["sourceUrl"] for row in self.records}
        self.hashes: set[str] = {row["sha256"] for row in self.records}

    def load_records(self) -> list[Record]:
        if not self.metadata_file.exists():
            return []
        lines = self.metadata_file.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def count(self, city: str, category: str) -> int:
        return sum(
            row["category"] == category and row.get("searchCity", row.get("city")) == city
            for row in self.records
        )

    def run_bucket(self, city: str, category: str, target: int) -> None:
        """Collect events for one (city, category) until `target` are saved."""
        saved = self.count(city, category)
        for page_number in range(1, self.args.max_pages + 1):
            if saved >= target:
                return
            visit(self.page, f"https://www.eventbrite.com/d/{CITIES[city]}/{category}--events/?page={page_number}")
            for url in collect_links(self.page, self.args.limit, self.seen):
                if saved >= target:
                    return
                self.seen.add(url)
                record = self.collect_event(url, city, category)
                if record:
                    self.save_record(record)
                    saved += 1
                time.sleep(0.5)

    def collect_event(self, url: str, city: str, category: str) -> Record | None:
        """Return a metadata record for one event page, or None if it should be skipped."""
        try:
            event = read_event(self.context, self.page, url)
            image_url = get_image_url(event)
            if not image_url or not event.get("startDate"):
                raise ValueError("no image or start date")

            filename, width, height, digest = save_image(self.context, image_url, self.args.output)
            if digest in self.hashes:
                return None

            date_matches: list[str] = []
            if self.args.require_date_text:
                date_matches = find_dates_in_image(self.args.output / filename)
                if not date_matches:
                    (self.args.output / filename).unlink()
                    return None
        except Blocked:
            raise
        except Exception as error:
            print("Skipped:", url, "-", error)
            return None

        return {
            "image": filename, "width": width, "height": height, "sha256": digest,
            "sourceUrl": url, "imageUrl": image_url,
            "searchCity": city, "venueCity": get_venue_city(event), "category": category,
            "title": event.get("name"), "startDate": event["startDate"], "endDate": event.get("endDate"),
            "location": event.get("location"), "description": event.get("description"),
            "collectedAt": datetime.now(timezone.utc).isoformat(),
            "dateVisibleOnImage": None,  # A page date is NOT proof it appears on the flyer.
            "dateTextCandidates": date_matches,
        }

    def save_record(self, record: Record) -> None:
        with self.metadata_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)
        self.hashes.add(record["sha256"])
        print("Saved:", record["image"], "-", record["title"])



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Eventbrite flyer images and page metadata.")
    parser.add_argument("--city", choices=CITIES, default="houston", help="City for single-bucket mode")
    parser.add_argument("--category", choices=CATEGORIES, default="arts", help="Category for single-bucket mode")
    parser.add_argument("--all", action="store_true", help="Collect across every category (and city)")
    parser.add_argument("--cities", nargs="+", choices=CITIES, help="Cities to use with --all (default: all)")
    parser.add_argument("--limit", type=int, default=5, help="Max new events per search page")
    parser.add_argument("--per-category", type=int, default=20, help="With --all: target per category, split across cities")
    parser.add_argument("--max-pages", type=int, default=2, help="Max search result pages per city/category")
    parser.add_argument("--require-date-text", action="store_true", help="Keep only images with OCR date text (needs tesseract)")
    parser.add_argument("--headed", action="store_true", help="Show the browser")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "collected")
    args = parser.parse_args()

    if min(args.limit, args.per_category, args.max_pages) < 1:
        parser.error("--limit, --per-category and --max-pages must be positive")
    if args.require_date_text and not shutil.which("tesseract"):
        parser.error("--require-date-text needs tesseract installed and on PATH")
    return args


def main() -> None:
    args = parse_args()
    (args.output / "images").mkdir(parents=True, exist_ok=True)

    cities = (args.cities or list(CITIES)) if args.all else [args.city]
    categories = CATEGORIES if args.all else [args.category]
    per_city_target = math.ceil(args.per_category / len(cities))

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not args.headed)
        try:
            page = browser.new_context().new_page()
            collector = Collector(page.context, page, args)
            for city in cities:
                for category in categories:
                    if args.all:
                        target = per_city_target
                    else:
                        target = collector.count(city, category) + args.limit
                    collector.run_bucket(city, category, target)
        except Blocked as error:
            print("Stopped, Eventbrite blocked the request:", error)
        finally:
            browser.close()


if __name__ == "__main__":
    main()