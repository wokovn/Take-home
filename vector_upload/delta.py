"""Decide ownership, version changes and withdrawal without network or disk access."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from google.genai.types import DocumentState
from bs4 import BeautifulSoup

SOURCE = "support.optisigns.com/hc/en-us"


def get_metadata_value(doc: Any, key: str) -> str:
    """Read a custom string metadata value from a Gemini File Search document."""
    for item in doc.custom_metadata or []:
        if item.key == key:
            return item.string_value or ""
    return ""


def article_url_matches(url: str, article_id: str) -> bool:
    prefix = f"https://{SOURCE}/articles/{article_id}"
    return article_id.isdecimal() and (url == prefix or url.startswith(prefix + "-"))


def manages(doc, article_id: str) -> bool:
    if not article_id.isdecimal():
        return False
    meta = {item.key: item.string_value for item in doc.custom_metadata or []}
    if "source" in meta:
        return meta["source"] == SOURCE
    # Legacy documents predate source tagging. Never claim a document by ID alone.
    url = meta.get("article_url") or ""
    return bool(meta.get("checksum") and (doc.display_name or "").startswith(article_id + "-")
                and article_url_matches(url, article_id))


def confirmed_unpublished(article, article_id: str) -> bool:
    if not isinstance(article, dict) or str(article.get("id")) != article_id:
        return False
    if article.get("draft") is True:
        return True
    body = article.get("body")
    if not isinstance(body, str):
        return False
    # A conversion bug or a media-only article must never trigger deletion.
    html = BeautifulSoup(body, "html.parser")
    return not html.get_text(strip=True) and all(
        tag.name in {"p", "br", "div", "span"} for tag in html.find_all(True)
    )


@dataclass(frozen=True)
class DeltaPlan:
    action: str
    delete_after_success: tuple[str, ...]
    reason: str = ""


def _source_time(value: str | None) -> datetime:
    """Treat legacy dates as UTC and missing dates as older than any known version."""
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    stamp = datetime.fromisoformat(value)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def plan_delta(versions: list[Any], checksum: str, updated_at: str | None = None) -> DeltaPlan:
    """Keep one matching active version. Defer changes while indexing is unresolved."""
    if any(d.state not in (DocumentState.STATE_ACTIVE, DocumentState.STATE_FAILED) for d in versions):
        raise RuntimeError("Remote document pending or in unknown state")
    active = [d for d in versions if d.state == DocumentState.STATE_ACTIVE]
    local_time = _source_time(updated_at)
    remote_times = {d.name: _source_time(get_metadata_value(d, "source_updated_at")) for d in active}
    # Check every active copy before cleanup: a matching hash may belong to an older copy.
    if remote_times and max(remote_times.values()) > local_time:
        return DeltaPlan("skipped", (), "remote source is newer or local timestamp is missing")
    matches = [d.name for d in active if get_metadata_value(d, "checksum") == checksum]
    obsolete = {d.name for d in versions}
    if matches:
        obsolete.remove(max(sorted(matches), key=remote_times.get))
        action = "skipped"
    else:
        action = "updated" if active else "added"
    return DeltaPlan(action, tuple(sorted(obsolete)))
