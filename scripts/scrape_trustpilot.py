"""Collect Trustpilot review text for human labeling.

The output defaults to the capstone hand-labeling schema:

    Review,Emotion,Sentiment,Topic

This script intentionally does not bypass CAPTCHA, bot checks, logins, IP
blocks, or rate limits. Browser mode waits for a human to complete any
verification shown by the website.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


TRUSTPILOT_HOST = "www.trustpilot.com"
API_BASE_URL = "https://api.trustpilot.com/v1"
DEFAULT_OUTPUT = Path("data/capstone_reviews.csv")

OUTPUT_COLUMNS = ["Review", "Emotion", "Sentiment", "Topic"]
METADATA_COLUMNS = ["Source", "Brand", "Stars", "Date", *OUTPUT_COLUMNS]

BLOCK_MARKERS = [
    "verifying your connection",
    "please wait while we verify your browser",
    "verification failed",
    "cf-chl",
    "cf-ray",
    "captcha challenge",
]

LOGIN_MARKERS = [
    "/users/connect",
    "log in or sign up below",
    "continue with email",
    "sign in with apple",
]


@dataclass(frozen=True)
class Target:
    original: str
    domain: str
    review_url: str
    start_page: int = 1


@dataclass
class ReviewRecord:
    review: str
    source: str = ""
    brand: str = ""
    stars: str = ""
    date: str = ""


class CollectionError(RuntimeError):
    """Raised when a source cannot be collected without bypass behavior."""


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_target(raw: str) -> Target:
    value = raw.strip()
    if not value:
        raise ValueError("Empty Trustpilot target")

    if not value.startswith(("http://", "https://")):
        domain = value.removeprefix("www.trustpilot.com/review/").strip("/")
        review_url = f"https://{TRUSTPILOT_HOST}/review/{domain}"
        return Target(original=raw, domain=domain, review_url=review_url)

    parsed = urlparse(value)
    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) >= 2 and path_parts[0] == "review":
        domain = path_parts[1]
    else:
        raise ValueError(f"Expected a Trustpilot review URL, got: {raw}")

    query = parse_qs(parsed.query)
    start_page = int(query.get("page", ["1"])[0] or "1")
    review_url = urlunparse(("https", TRUSTPILOT_HOST, f"/review/{domain}", "", "", ""))
    return Target(original=raw, domain=domain, review_url=review_url, start_page=start_page)


def page_url(target: Target, page_number: int) -> str:
    if page_number <= 1:
        return target.review_url
    return f"{target.review_url}?{urlencode({'page': page_number})}"


def read_targets(args: argparse.Namespace) -> list[Target]:
    raw_targets: list[str] = []
    if args.urls:
        raw_targets.extend(args.urls)

    if args.urls_file:
        path = Path(args.urls_file)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    raw_targets.append(line)
        elif not args.urls:
            raise FileNotFoundError(f"URL file not found: {path}")

    targets: list[Target] = []
    seen: set[str] = set()
    for raw in raw_targets:
        target = normalize_target(raw)
        key = target.review_url
        if key not in seen:
            targets.append(target)
            seen.add(key)
    return targets


def build_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def fetch_html(session: requests.Session, url: str, timeout: float) -> str:
    response = session.get(url, timeout=timeout)
    lower_body = response.text[:5000].lower()
    if response.status_code in {401, 403, 429, 503} or is_blocked_html(lower_body):
        raise CollectionError(
            f"Blocked or challenged while requesting {url} "
            f"(HTTP {response.status_code}). No bypass was attempted."
        )
    response.raise_for_status()
    return response.text


def is_blocked_html(html: str) -> bool:
    lower_body = html[:5000].lower()
    return any(marker in lower_body for marker in BLOCK_MARKERS)


def is_login_page(url: str, html: str) -> bool:
    lower_url = url.lower()
    lower_body = html[:5000].lower()
    return any(marker in lower_url or marker in lower_body for marker in LOGIN_MARKERS)


def parse_jsonld_reviews(soup: BeautifulSoup, source: str, brand: str) -> list[ReviewRecord]:
    records: list[ReviewRecord] = []
    for script in soup.select('script[type="application/ld+json"]'):
        raw = script.string or script.get_text()
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue

        for item in iter_json_objects(payload):
            item_type = item.get("@type")
            item_types = item_type if isinstance(item_type, list) else [item_type]
            if "Review" not in item_types:
                continue

            review_text = clean_text(item.get("reviewBody") or item.get("description"))
            if not review_text:
                continue

            rating = item.get("reviewRating") or {}
            records.append(
                ReviewRecord(
                    review=review_text,
                    source=source,
                    brand=brand,
                    stars=clean_text(rating.get("ratingValue") if isinstance(rating, dict) else ""),
                    date=clean_text(item.get("datePublished")),
                )
            )
    return records


def parse_next_data_reviews(soup: BeautifulSoup, source: str, brand: str) -> list[ReviewRecord]:
    script = soup.find("script", id="__NEXT_DATA__")
    if not script:
        return []

    raw = script.string or script.get_text()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []

    records: list[ReviewRecord] = []
    for item in iter_json_objects(payload):
        text = clean_text(item.get("text") or item.get("reviewText") or item.get("reviewBody"))
        if not text:
            continue

        has_review_shape = any(key in item for key in ("stars", "rating", "consumer", "experiencedAt", "reviewRating"))
        if not has_review_shape:
            continue

        records.append(
            ReviewRecord(
                review=text,
                source=source,
                brand=brand,
                stars=clean_text(item.get("stars") or item.get("rating")),
                date=clean_text(item.get("experiencedAt") or item.get("createdAt") or item.get("datePublished")),
            )
        )
    return records


def parse_html_reviews(soup: BeautifulSoup, source: str, brand: str) -> list[ReviewRecord]:
    card_selectors = [
        "article[data-service-review-card-paper]",
        "div[data-service-review-card-paper]",
        "article[data-testid='review-card']",
        "section[data-testid='review-card']",
    ]
    text_selectors = [
        "[data-service-review-text-typography]",
        "[data-testid='review-text']",
        "p",
    ]

    cards = []
    for selector in card_selectors:
        cards.extend(soup.select(selector))
    records: list[ReviewRecord] = []

    for card in cards:
        text = ""
        for selector in text_selectors:
            element = card.select_one(selector)
            if element:
                text = clean_text(element.get_text(" ", strip=True))
                if text:
                    break

        if not text:
            continue

        stars = ""
        rating_img = card.select_one("img[alt*='Rated']")
        if rating_img:
            match = re.search(r"Rated\s+(\d+)", rating_img.get("alt", ""))
            if match:
                stars = match.group(1)

        date = ""
        date_element = card.select_one("time")
        if date_element:
            date = clean_text(date_element.get("datetime") or date_element.get_text(" ", strip=True))

        records.append(ReviewRecord(review=text, source=source, brand=brand, stars=stars, date=date))

    return records


def parse_reviews_from_html(html: str, source: str, brand: str) -> list[ReviewRecord]:
    soup = BeautifulSoup(html, "html.parser")
    records: list[ReviewRecord] = []
    records.extend(parse_jsonld_reviews(soup, source, brand))
    records.extend(parse_next_data_reviews(soup, source, brand))
    records.extend(parse_html_reviews(soup, source, brand))
    return dedupe_records(records)


def parse_browser_reviews_from_html(html: str, source: str, brand: str) -> list[ReviewRecord]:
    soup = BeautifulSoup(html, "html.parser")
    records = parse_jsonld_reviews(soup, source, brand)
    if records:
        return dedupe_records(records)
    return dedupe_records(parse_html_reviews(soup, source, brand))


def iter_json_objects(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from iter_json_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_json_objects(child)


def dedupe_records(records: Iterable[ReviewRecord]) -> list[ReviewRecord]:
    unique: list[ReviewRecord] = []
    seen: set[str] = set()
    for record in records:
        review = clean_text(record.review)
        if not review:
            continue
        key = review.casefold()
        if key in seen:
            continue
        seen.add(key)
        record.review = review
        unique.append(record)
    return unique


def natural_sort_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", str(path).casefold())
    return [int(part) if part.isdigit() else part for part in parts]


def collect_html_reviews(
    targets: list[Target],
    max_pages: int,
    delay: float,
    timeout: float,
    user_agent: str,
    limit: int | None,
    verbose: bool,
) -> list[ReviewRecord]:
    session = build_session(user_agent)
    records: list[ReviewRecord] = []

    for target in targets:
        if verbose:
            print(f"Collecting HTML pages for {target.domain}", file=sys.stderr)

        empty_pages = 0
        start = target.start_page
        stop = start + max_pages
        for page_number in range(start, stop):
            url = page_url(target, page_number)
            if verbose:
                print(f"  GET {url}", file=sys.stderr)

            html = fetch_html(session, url, timeout=timeout)
            page_records = parse_reviews_from_html(html, source=url, brand=target.domain)
            if verbose:
                print(f"  parsed {len(page_records)} reviews", file=sys.stderr)

            if not page_records:
                empty_pages += 1
                if empty_pages >= 2:
                    break
            else:
                empty_pages = 0
                records.extend(page_records)

            if limit and len(records) >= limit:
                return dedupe_records(records)[:limit]

            time.sleep(delay)

    records = dedupe_records(records)
    return records[:limit] if limit else records


def expand_review_text(page: Any) -> None:
    selectors = [
        "article button:has-text('See more')",
        "article a:has-text('See more')",
        "[data-service-review-card-paper] button:has-text('See more')",
        "[data-service-review-card-paper] a:has-text('See more')",
    ]
    for selector in selectors:
        for _ in range(40):
            locator = page.locator(selector)
            try:
                count = locator.count()
            except Exception:
                break
            if count == 0:
                break
            try:
                locator.first.click(timeout=1000)
                page.wait_for_timeout(250)
            except Exception:
                break


def wait_for_manual_verification(page: Any, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    print(
        "Browser verification is showing. Complete it in the opened browser window; "
        "the script will continue automatically.",
        file=sys.stderr,
    )
    while time.monotonic() < deadline:
        try:
            if not is_blocked_html(page.content()):
                return
        except Exception:
            pass
        page.wait_for_timeout(3000)
    raise CollectionError("Timed out waiting for manual browser verification.")


def wait_for_manual_login(page: Any, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    print(
        "Trustpilot redirected to login. Sign in in the opened browser window; "
        "the script will retry the review page after login completes.",
        file=sys.stderr,
    )
    while time.monotonic() < deadline:
        try:
            if not is_login_page(page.url, page.content()):
                return
        except Exception:
            pass
        page.wait_for_timeout(3000)
    raise CollectionError("Timed out waiting for manual Trustpilot login.")


def parse_browser_reviews_after_wait(page: Any, source: str, brand: str, max_wait_seconds: float = 8.0) -> list[ReviewRecord]:
    deadline = time.monotonic() + max_wait_seconds
    best_records: list[ReviewRecord] = []
    stable_count = 0

    while time.monotonic() < deadline:
        try:
            records = parse_browser_reviews_from_html(page.content(), source=source, brand=brand)
        except Exception:
            page.wait_for_timeout(1000)
            continue
        if len(records) > len(best_records):
            best_records = records
            stable_count = 0
        else:
            stable_count += 1

        if len(best_records) >= 20 or (best_records and stable_count >= 2):
            break

        page.wait_for_timeout(1000)

    return best_records


def collect_browser_reviews(
    targets: list[Target],
    max_pages: int,
    delay: float,
    timeout: float,
    limit: int | None,
    verbose: bool,
    profile_dir: Path,
    manual_check_timeout: float,
) -> list[ReviewRecord]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise CollectionError("Browser mode requires Playwright. Run: pip install playwright") from exc

    records: list[ReviewRecord] = []
    profile_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            viewport={"width": 1366, "height": 900},
            locale="en-US",
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.set_default_timeout(timeout * 1000)

        try:
            for target in targets:
                if verbose:
                    print(f"Collecting browser pages for {target.domain}", file=sys.stderr)

                empty_pages = 0
                start = target.start_page
                stop = start + max_pages
                for page_number in range(start, stop):
                    url = page_url(target, page_number)
                    if verbose:
                        print(f"  OPEN {url}", file=sys.stderr)

                    page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
                    page.wait_for_timeout(1500)
                    if is_blocked_html(page.content()):
                        wait_for_manual_verification(page, manual_check_timeout)
                        page.wait_for_load_state("domcontentloaded", timeout=timeout * 1000)
                    if is_login_page(page.url, page.content()):
                        wait_for_manual_login(page, manual_check_timeout)
                        page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
                        page.wait_for_timeout(1500)
                        if is_login_page(page.url, page.content()):
                            raise CollectionError(f"Trustpilot still requires login for {url}.")
                        if is_blocked_html(page.content()):
                            wait_for_manual_verification(page, manual_check_timeout)
                            page.wait_for_load_state("domcontentloaded", timeout=timeout * 1000)

                    html = page.content()
                    if is_blocked_html(html):
                        raise CollectionError(f"Browser verification still blocks {url}.")

                    page_records = parse_browser_reviews_after_wait(page, source=url, brand=target.domain)
                    if not page_records:
                        expand_review_text(page)
                        page_records = parse_browser_reviews_after_wait(page, source=url, brand=target.domain)
                    if verbose:
                        print(f"  parsed {len(page_records)} reviews", file=sys.stderr)

                    if not page_records:
                        empty_pages += 1
                        if empty_pages >= 2:
                            break
                    else:
                        empty_pages = 0
                        records.extend(page_records)

                    if limit and len(records) >= limit:
                        return dedupe_records(records)[:limit]

                    page.wait_for_timeout(delay * 1000)
        finally:
            context.close()

    records = dedupe_records(records)
    return records[:limit] if limit else records


def html_files_from_dirs(dirs: list[str]) -> list[str]:
    files: list[Path] = []
    for raw_dir in dirs:
        directory = Path(raw_dir)
        if not directory.exists():
            raise FileNotFoundError(f"HTML directory not found: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"Expected a directory: {directory}")
        files.extend(directory.rglob("*.html"))
        files.extend(directory.rglob("*.htm"))
    unique_files = sorted(set(files), key=natural_sort_key)
    return [str(path) for path in unique_files]


def api_headers(api_key: str) -> dict[str, str]:
    return {"apikey": api_key, "Accept": "application/json"}


def api_get(session: requests.Session, path: str, api_key: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = session.get(f"{API_BASE_URL}{path}", headers=api_headers(api_key), params=params, timeout=30)
    if response.status_code in {401, 403}:
        raise CollectionError("Trustpilot API rejected the API key or access level.")
    if response.status_code == 429:
        raise CollectionError("Trustpilot API rate limit reached. Retry later or lower the request volume.")
    response.raise_for_status()
    return response.json()


def find_business_unit_id(session: requests.Session, api_key: str, domain: str) -> str:
    payload = api_get(
        session,
        "/business-units/search",
        api_key,
        params={"query": domain, "perpage": 20},
    )
    business_units = payload.get("businessUnits", [])
    if not business_units:
        raise CollectionError(f"No Trustpilot business unit found for {domain}")

    normalized_domain = domain.casefold()
    for unit in business_units:
        name = unit.get("name") or {}
        identifying = clean_text(name.get("identifying")).casefold()
        referring = [clean_text(value).casefold() for value in name.get("referring", [])]
        if normalized_domain == identifying or normalized_domain in referring:
            return clean_text(unit.get("id"))

    return clean_text(business_units[0].get("id"))


def collect_api_reviews(
    targets: list[Target],
    api_key: str,
    max_pages: int,
    delay: float,
    limit: int | None,
    verbose: bool,
) -> list[ReviewRecord]:
    session = requests.Session()
    records: list[ReviewRecord] = []

    for target in targets:
        business_unit_id = find_business_unit_id(session, api_key, target.domain)
        if verbose:
            print(f"Collecting API reviews for {target.domain} ({business_unit_id})", file=sys.stderr)

        page_token = None
        for _ in range(max_pages):
            params = {"pageToken": page_token} if page_token else None
            payload = api_get(session, f"/business-units/{business_unit_id}/all-reviews", api_key, params=params)
            page_reviews = payload.get("reviews", [])
            if not page_reviews:
                break

            for item in page_reviews:
                text = clean_text(item.get("text"))
                if not text:
                    continue
                records.append(
                    ReviewRecord(
                        review=text,
                        source=target.review_url,
                        brand=target.domain,
                        stars=clean_text(item.get("stars")),
                        date=clean_text(item.get("experiencedAt") or item.get("createdAt")),
                    )
                )

            if limit and len(records) >= limit:
                return dedupe_records(records)[:limit]

            page_token = payload.get("nextPageToken")
            if not page_token:
                break
            time.sleep(delay)

    records = dedupe_records(records)
    return records[:limit] if limit else records


def collect_local_html(files: list[str], limit: int | None, verbose: bool) -> list[ReviewRecord]:
    records: list[ReviewRecord] = []
    for raw_path in files:
        path = Path(raw_path)
        if verbose:
            print(f"Parsing local HTML file {path}", file=sys.stderr)
        html = path.read_text(encoding="utf-8", errors="ignore")
        records.extend(parse_reviews_from_html(html, source=str(path), brand=path.stem))
        if limit and len(records) >= limit:
            break
    records = dedupe_records(records)
    return records[:limit] if limit else records


def write_csv(records: list[ReviewRecord], output: Path, include_metadata: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = METADATA_COLUMNS if include_metadata else OUTPUT_COLUMNS
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {
                "Review": record.review,
                "Emotion": "",
                "Sentiment": "",
                "Topic": "",
            }
            if include_metadata:
                row.update(
                    {
                        "Source": record.source,
                        "Brand": record.brand,
                        "Stars": record.stars,
                        "Date": record.date,
                    }
                )
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Trustpilot review text into a capstone labeling CSV.")
    parser.add_argument("--urls", nargs="*", help="Trustpilot review URLs or domains.")
    parser.add_argument("--urls-file", help="File with one Trustpilot URL/domain per line.")
    parser.add_argument("--html-file", action="append", default=[], help="Parse a locally saved Trustpilot HTML file.")
    parser.add_argument("--html-dir", action="append", default=[], help="Parse all .html/.htm files in a directory.")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path.")
    parser.add_argument("--source", choices=["auto", "html", "api", "browser"], default="auto", help="Collection source.")
    parser.add_argument("--api-key", default=os.getenv("TRUSTPILOT_API_KEY"), help="Trustpilot API key.")
    parser.add_argument("--max-pages", type=int, default=5, help="Maximum pages per Trustpilot target.")
    parser.add_argument("--delay", type=float, default=3.0, help="Delay between page/API requests in seconds.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--limit", type=int, help="Maximum total reviews to write.")
    parser.add_argument("--include-metadata", action="store_true", help="Include source, brand, stars, and date columns.")
    parser.add_argument(
        "--browser-profile-dir",
        type=Path,
        default=Path(".browser-profile/trustpilot"),
        help="Persistent browser profile directory for --source browser.",
    )
    parser.add_argument(
        "--manual-check-timeout",
        type=float,
        default=300.0,
        help="Seconds to wait while you manually complete website verification in browser mode.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print progress to stderr.")
    parser.add_argument(
        "--user-agent",
        default="CapstoneReviewCollector/1.0 (educational research; no bypass)",
        help="User-Agent sent in HTML mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_pages < 1:
        raise SystemExit("--max-pages must be at least 1")
    if args.delay < 0:
        raise SystemExit("--delay cannot be negative")

    records: list[ReviewRecord] = []
    local_html_files = [*args.html_file, *html_files_from_dirs(args.html_dir)]
    if local_html_files:
        records.extend(collect_local_html(local_html_files, args.limit, args.verbose))

    if not args.html_file and not args.html_dir and not args.urls and not args.urls_file:
        args.urls_file = "trustpilot_urls.txt"
    targets = read_targets(args) if args.urls or args.urls_file else []
    source = args.source
    if source == "auto":
        source = "api" if args.api_key else "html"

    if targets:
        if source == "api":
            if not args.api_key:
                raise SystemExit("--source api requires --api-key or TRUSTPILOT_API_KEY.")
            records.extend(
                collect_api_reviews(
                    targets=targets,
                    api_key=args.api_key,
                    max_pages=args.max_pages,
                    delay=args.delay,
                    limit=args.limit,
                    verbose=args.verbose,
                )
            )
        else:
            if source == "browser":
                records.extend(
                    collect_browser_reviews(
                        targets=targets,
                        max_pages=args.max_pages,
                        delay=args.delay,
                        timeout=args.timeout,
                        limit=args.limit,
                        verbose=args.verbose,
                        profile_dir=args.browser_profile_dir,
                        manual_check_timeout=args.manual_check_timeout,
                    )
                )
            else:
                records.extend(
                    collect_html_reviews(
                        targets=targets,
                        max_pages=args.max_pages,
                        delay=args.delay,
                        timeout=args.timeout,
                        user_agent=args.user_agent,
                        limit=args.limit,
                        verbose=args.verbose,
                    )
                )

    records = dedupe_records(records)
    if args.limit:
        records = records[: args.limit]

    write_csv(records, args.output, args.include_metadata)
    print(f"Wrote {len(records)} reviews to {args.output}")
    if not records:
        print(
            "No reviews were collected. If HTML mode was blocked, use Trustpilot API mode or parse saved HTML files.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CollectionError as exc:
        print(f"Collection stopped: {exc}", file=sys.stderr)
        raise SystemExit(2)
