"""Scrape OptiSigns Zendesk Help Center articles and convert HTML bodies to clean Markdown."""

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup, Tag
from markdownify import markdownify

# Zendesk Help Center API endpoint and retry policy.
URL = "https://support.optisigns.com/api/v2/help_center/en-us/articles.json"
BASE_DIR = Path(__file__).resolve().parent
_DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR / "data")
RAW_DIR = _DEFAULT_DATA_DIR / "raw"
MD_DIR = _DEFAULT_DATA_DIR / "markdown"

PER_PAGE = 100
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
MAX_SLUG_LENGTH = 80
MAX_HEADING_LEVEL = 6
CHECKSUM_PREVIEW_LENGTH = 10
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# HTML elements, class/id tokens, and boilerplate headings stripped before Markdown conversion.
REMOVE_TAGS = ["script", "style", "nav", "header", "footer", "aside", "iframe", "hr", "video", "img"]
AD_NAV_KEYWORDS = ("nav", "navbar", "sidebar", "breadcrumb", "ad", "ads", "banner", "promo", "sponsor")
HEADING_LEVELS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
FOOTER_HEADINGS = {
    "related articles",
    "contact support",
    "need help?",
    "still have questions?",
    "that's all!",
    "that’s all!",
}


def slugify(text: str) -> str:
    """Convert an article title into a bounded, filesystem-safe lowercase slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:MAX_SLUG_LENGTH].rstrip("-") or "article"


def clean_html(html: str) -> str:
    """Strip nav/ads/boilerplate footers from article HTML and render clean Markdown."""
    soup = BeautifulSoup(html, "html.parser")

    # 1. Remove nav, script, style, and non-text media tags
    for tag in soup.find_all(REMOVE_TAGS):
        if isinstance(tag, Tag):
            tag.decompose()

    # 2. Remove nav/ad elements by class or id
    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        classes = tag.get_attribute_list("class")
        tag_id = str(tag.get("id") or "")
        tokens = [str(t).lower() for t in [*classes, tag_id] if t]
        if any(tok in AD_NAV_KEYWORDS for tok in tokens):
            tag.decompose()

    # 3. Remove boilerplate footer sections (including bare text and deeper subheadings)
    for heading in list(soup.find_all(["h1", "h2", "h3", "h4"])):
        if not isinstance(heading, Tag) or heading.attrs is None:
            continue
        if heading.get_text(strip=True).lower() in FOOTER_HEADINGS:
            footer_level = HEADING_LEVELS.get(heading.name, MAX_HEADING_LEVEL)
            for sib in list(heading.next_siblings):
                if isinstance(sib, Tag):
                    if sib.name in HEADING_LEVELS and HEADING_LEVELS[sib.name] <= footer_level:
                        break
                    sib.decompose()
                else:
                    sib.extract()
            heading.decompose()

    # 4. Convert to Markdown preserving headings, relative links, code blocks, and tables
    md = markdownify(str(soup), heading_style="ATX", table_infer_header=True)
    md = md.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md


def _retry_delay(response: Any, attempt: int) -> float:
    """Respect Retry-After header when present; otherwise use exponential backoff."""
    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after is not None:
        try:
            delay = float(retry_after)
            if delay >= 0:
                return delay
        except (TypeError, ValueError):
            pass
    return float(2 ** attempt)


def fetch_page(url: str, params: dict[str, Any] | None = None, max_retries: int = MAX_RETRIES) -> dict[str, Any]:
    """Fetch a single Zendesk API page with retry/backoff on 429, 5xx, and transient errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(float(2 ** attempt))
                continue
            raise

        status_code = getattr(response, "status_code", 200)
        if status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
            time.sleep(_retry_delay(response, attempt))
            continue

        response.raise_for_status()
        return response.json()

    if last_error:
        raise last_error
    raise RuntimeError(f"Failed to fetch page: {url}")


def _resolve_limit(limit: int | None) -> int | None:
    """Resolve optional article cap from CLI --limit or MAX_ARTICLES env var."""
    if limit is not None:
        if limit <= 0:
            raise ValueError("Article limit must be positive")
        return limit
    env_limit = (os.getenv("MAX_ARTICLES") or "").strip()
    if not env_limit:
        return None
    parsed = int(env_limit)
    if parsed <= 0:
        raise ValueError("MAX_ARTICLES must be positive")
    return parsed


def main(limit: int | None = None) -> dict[str, Any]:
    """Paginate the Help Center API, clean articles, write raw/md files, and return scrape stats."""
    MD_DIR.mkdir(parents=True, exist_ok=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    for directory, pattern in ((MD_DIR, "*.md"), (RAW_DIR, "*.html")):
        for path in directory.glob(pattern):
            existing.setdefault(path.stem.split("-", 1)[0], []).append(path)
    effective_limit = _resolve_limit(limit)
    next_url: str | None = URL
    params: dict[str, Any] | None = {"per_page": PER_PAGE}

    saved_articles: list[dict[str, Any]] = []
    skipped_draft = 0
    skipped_empty = 0
    pages_fetched = 0

    seen_ids = set()
    expected = None
    complete = effective_limit is None
    visited = set()
    while next_url:
        if next_url in visited:
            raise ValueError("Zendesk pagination repeated a page")
        visited.add(next_url)
        payload = fetch_page(next_url, params=params)
        pages_fetched += 1
        if pages_fetched == 1:
            expected = payload.get("count")
        complete &= payload.get("count") == expected and "next_page" in payload
        articles = payload["articles"]
        params = None  # Subsequent next_page URLs already contain query parameters

        for article in articles:
            seen_ids.add(str(article["id"]))
            if article.get("draft"):
                skipped_draft += 1
                continue
            raw_body = article.get("body")
            if not raw_body:
                skipped_empty += 1
                continue

            body_md = clean_html(raw_body)
            if not body_md:
                skipped_empty += 1
                continue

            article_id = str(article["id"])
            slug = f"{article_id}-{slugify(article['title'])}"
            content = f"# {article['title']}\n\nArticle URL: {article['html_url']}\n\n{body_md}\n"
            md_path = MD_DIR / f"{slug}.md"
            data = content.encode("utf-8")
            checksum = hashlib.sha256(data).hexdigest()
            raw_path = RAW_DIR / f"{slug}.html"
            for path, payload_bytes in ((md_path, data), (raw_path, raw_body.encode("utf-8"))):
                if not path.exists() or path.read_bytes() != payload_bytes:
                    path.write_bytes(payload_bytes)
            for old in existing.get(article_id, []):
                if old not in (md_path, raw_path):
                    old.unlink(missing_ok=True)
            print(f"Scraped: {slug} ({checksum[:CHECKSUM_PREVIEW_LENGTH]})")

            saved_articles.append(
                {
                    "article_id": article_id,
                    "slug": slug,
                    "title": article["title"],
                    "article_url": article["html_url"],
                    "updated_at": article.get("updated_at") or "",
                    "checksum": checksum,
                    "md_path": str(md_path),
                }
            )

            if effective_limit is not None and len(saved_articles) >= effective_limit:
                next_url = None
                break

        if next_url is not None:
            next_url = payload.get("next_page")

    # Ephemeral input for separate scrape/upload commands, never a record of remote state.
    sources = {
        a["slug"]: {"updated_at": a["updated_at"], "checksum": a["checksum"]}
        for a in saved_articles
    }
    snapshot = MD_DIR.parent / "source.json"
    staging = snapshot.with_suffix(".tmp")
    staging.write_text(json.dumps(sources), encoding="utf-8")
    staging.replace(snapshot)

    return {
        "saved": len(saved_articles),
        "full_scan": bool(complete and seen_ids and len(seen_ids) == expected),
        "limited": effective_limit is not None,
        "seen_ids": seen_ids,
        "skipped_draft": skipped_draft,
        "skipped_empty": skipped_empty,
        "pages_fetched": pages_fetched,
        "articles": saved_articles,
    }


if __name__ == "__main__":
    main()
