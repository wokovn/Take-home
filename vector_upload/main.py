"""Delta uploader for syncing local Markdown articles to a Gemini File Search Store."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
import hashlib
import json
import math
import requests
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai

from google.genai.types import DocumentState
from scrape.main import URL, REQUEST_TIMEOUT
from vector_upload.delta import (
    SOURCE, article_url_matches, confirmed_unpublished, get_metadata_value, manages, plan_delta,
)

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = Path(os.getenv("DATA_DIR") or (ROOT_DIR / "scrape" / "data"))
MD_DIR = DATA_DIR / "markdown"

# Default chunking and concurrency settings (overridable via environment variables).
MAX_TOKENS_PER_CHUNK = int(os.getenv("MAX_TOKENS_PER_CHUNK") or 400)
MAX_OVERLAP_TOKENS = int(os.getenv("MAX_OVERLAP_TOKENS") or 50)

DOCUMENT_PAGE_SIZE = 20  # Gemini documents.list maximum, default is 10.
METADATA_PROGRESS_INTERVAL = 100
DEFAULT_UPLOAD_WORKERS = 4
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_POLL_TIMEOUT_SECONDS = 120.0
# Article URL header is injected near the top of each generated Markdown file.
HEADER_SCAN_LINES = 5

# Match word tokens and individual punctuation characters to approximate subword tokenization.
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate_tokens(text: str) -> int:
    """Estimate subword/punctuation token count locally for Markdown text."""
    return len(TOKEN_PATTERN.findall(text))


def estimate_chunks(
    text: str,
    max_tokens_per_chunk: int = MAX_TOKENS_PER_CHUNK,
    max_overlap_tokens: int = MAX_OVERLAP_TOKENS,
) -> int:
    """Estimate chunk count matching Gemini's white_space_config."""
    tokens = estimate_tokens(text)
    if tokens == 0:
        return 0
    if tokens <= max_tokens_per_chunk:
        return 1
    step = max(1, max_tokens_per_chunk - max_overlap_tokens)
    return math.ceil((tokens - max_overlap_tokens) / step)


def extract_article_url(text: str) -> str:
    """Read the injected 'Article URL:' header from the top of a Markdown article."""
    for line in text.splitlines()[:HEADER_SCAN_LINES]:
        if line.startswith("Article URL:"):
            return line.removeprefix("Article URL:").strip()
    return ""


def _ensure_api_key() -> str:
    """Resolve Gemini API key from GEMINI_API_KEY, GOOGLE_API_KEY, or generic API_KEY."""
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY (or API_KEY) in environment")
    if not os.getenv("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = api_key
    return api_key


def resolve_store_name(client: Any, *, create: bool = False) -> str:
    """Return configured store name, or find/create the default store by display_name."""
    store_name = (os.getenv("GEMINI_FILE_SEARCH_STORE_NAME") or "").strip()
    if store_name:
        return store_name

    display_name = (os.getenv("GEMINI_STORE_DISPLAY_NAME") or "optibot-support-docs").strip()
    matches = [store.name for store in client.file_search_stores.list()
               if store.display_name == display_name and store.name]
    if len(matches) > 1:
        raise ValueError("Multiple stores match. Set GEMINI_FILE_SEARCH_STORE_NAME explicitly.")
    if matches:
        return matches[0]
    if not create:
        return ""
    created = client.file_search_stores.create(config={"display_name": display_name})
    return created.name


def _safe_delete_doc(client: Any, doc_name: str) -> bool:
    """Force-delete a superseded remote document, returning False instead of crashing on error."""
    try:
        client.file_search_stores.documents.delete(
            name=doc_name,
            config={"force": True},
        )
        return True
    except Exception as exc:
        if getattr(exc, "code", None) == HTTPStatus.NOT_FOUND:
            return True
        print(f"[WARN] Failed to delete old doc {doc_name}: {type(exc).__name__}")
        return False


def _remote_index(client: Any, store_name: str) -> dict[str, list[Any]]:
    """Keep every version until we know which one matches the current source."""
    grouped: dict[str, list[Any]] = {}
    print("Loading Gemini document metadata...", flush=True)
    start = time.monotonic()
    documents = client.file_search_stores.documents.list(
        parent=store_name, config={"page_size": DOCUMENT_PAGE_SIZE}
    )
    count = 0
    for count, doc in enumerate(documents, start=1):
        article_id = get_metadata_value(doc, "article_id")
        if doc.name and manages(doc, article_id):
            grouped.setdefault(article_id, []).append(doc)
        if count % METADATA_PROGRESS_INTERVAL == 0:
            print(f"  Read {count} documents...", flush=True)
    print(f"Loaded metadata for {count} documents in {time.monotonic() - start:.1f}s.")
    return grouped


def _poll_operation(
    client: Any,
    operation: Any,
    *,
    poll_interval: float,
    poll_timeout: float,
) -> tuple[Any, str | None]:
    """Poll a Gemini indexing operation until completion, error, or timeout."""
    deadline = time.monotonic() + poll_timeout
    while not operation.done:
        if time.monotonic() >= deadline:
            return operation, f"Timed out waiting for indexing after {poll_timeout}s"
        time.sleep(poll_interval)
        operation = client.operations.get(operation)
    if operation.error:
        return operation, str(operation.error)
    return operation, None


@dataclass(frozen=True)
class UploadSettings:
    max_tokens_per_chunk: int
    max_overlap_tokens: int
    poll_interval: float
    poll_timeout: float


def _sync_single_file(
    md_path: Path,
    *,
    client: Any,
    store_name: str,
    versions: list[Any],
    dry_run: bool,
    source: dict[str, str],
    settings: UploadSettings,
) -> tuple[str, int, int]:
    """Return the action, indexed chunks and number of deletes to retry."""
    text = md_path.read_text(encoding="utf-8")
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    plan = plan_delta(versions, checksum, source.get("updated_at"))
    reason = f" ({plan.reason})" if plan.reason else ""
    if dry_run:
        print(f"[PLAN] {plan.action} {md_path.name}, delete {len(plan.delete_after_success)} old version(s){reason}")
        return plan.action, 0, 0

    chunks = 0
    if plan.action != "skipped":
        chunks = _upload_verified(client, store_name, md_path, text, checksum, source.get("updated_at"), settings)
    remaining = sum(not _safe_delete_doc(client, name) for name in plan.delete_after_success)
    print(f"[{plan.action.upper()}] {md_path.name}{reason}")
    return plan.action, chunks, remaining


def _upload_verified(client, store_name, md_path, text, checksum, updated_at, settings: UploadSettings) -> int:
    """Return the estimated chunk count only after verifying the active replacement."""
    article_id = md_path.stem.split("-", 1)[0]
    article_url = extract_article_url(text)
    chunks = estimate_chunks(text, settings.max_tokens_per_chunk, settings.max_overlap_tokens)
    upload_config = {
        "display_name": md_path.stem,
        "mime_type": "text/markdown",
        "chunking_config": {
            "white_space_config": {
                "max_tokens_per_chunk": settings.max_tokens_per_chunk,
                "max_overlap_tokens": settings.max_overlap_tokens,
            }
        },
        "custom_metadata": [
            {"key": "article_id", "string_value": article_id},
            {"key": "source", "string_value": SOURCE},
            {"key": "article_url", "string_value": article_url},
            {"key": "checksum", "string_value": checksum},
            {"key": "estimated_chunks", "numeric_value": chunks},
        ],
    }

    if updated_at:
        upload_config["custom_metadata"].append(
            {"key": "source_updated_at", "string_value": updated_at}
        )

    # A lost response may mean the upload succeeded. Re-list next run instead of
    # blindly retrying a non-idempotent create request.
    operation = client.file_search_stores.upload_to_file_search_store(
        file_search_store_name=store_name, file=md_path, config=upload_config
    )
    operation, error = _poll_operation(
        client, operation, poll_interval=settings.poll_interval, poll_timeout=settings.poll_timeout
    )
    if error:
        raise RuntimeError(error)
    name = getattr(operation.response, "document_name", None)
    if not name:
        raise RuntimeError("Indexing returned no document identifier")
    if "/" not in name:
        name = f"{store_name}/documents/{name}"
    if not name.startswith(f"{store_name}/documents/"):
        raise RuntimeError("Unexpected document store")
    new = client.file_search_stores.documents.get(name=name)
    if (new.name != name or new.state != DocumentState.STATE_ACTIVE
            or get_metadata_value(new, "source") != SOURCE
            or get_metadata_value(new, "article_id") != article_id
            or get_metadata_value(new, "checksum") != checksum):
        raise RuntimeError("Replacement not confirmed active with matching metadata")
    return chunks


def prune_missing(client, remote, seen_ids, dry_run, unavailable=()):
    """Confirm missing managed articles individually before deleting any version."""
    removed = 0
    retry = []
    for article_id in sorted(remote.keys() - seen_ids):
        docs = remote[article_id]
        urls = [get_metadata_value(d, "article_url") for d in docs]
        if not all(article_url_matches(url, article_id) for url in urls):
            continue
        if any(d.state not in (DocumentState.STATE_ACTIVE, DocumentState.STATE_FAILED) for d in docs):
            retry.append(article_id)
            continue
        try:
            response = requests.get(f"{URL.removesuffix('.json')}/{article_id}.json",
                                    timeout=REQUEST_TIMEOUT, allow_redirects=False)
            if response.status_code == HTTPStatus.OK:
                if article_id not in unavailable:
                    continue
                if not confirmed_unpublished(response.json().get("article"), article_id):
                    retry.append(article_id)
                    continue
            elif response.status_code != HTTPStatus.NOT_FOUND or response.json().get("error") != "RecordNotFound":
                retry.append(article_id)
                continue
        except (requests.RequestException, ValueError, AttributeError):
            retry.append(article_id)
            continue
        if dry_run or all(_safe_delete_doc(client, doc.name) for doc in docs):
            removed += 1
            print(f"[{'PLAN' if dry_run else 'REMOVED'}] remove article {article_id}")
        else:
            retry.append(article_id)
    return removed, retry


def _load_snapshot(allow_empty: bool):
    snapshot = MD_DIR.parent / "source.json"
    sources = {}
    # A limited scrape must not process stale files from a previous full run.
    if snapshot.exists():
        sources = json.loads(snapshot.read_text(encoding="utf-8"))
        if any(Path(slug).name != slug for slug in sources):
            raise ValueError("Invalid article filename in source.json")
        md_files = [MD_DIR / f"{slug}.md" for slug in sources]
    else:
        md_files = sorted(MD_DIR.glob("*.md"))
    if not md_files and not (allow_empty and snapshot.exists()):
        raise FileNotFoundError(f"No markdown files found in {MD_DIR}")
    saved_ids = {path.stem.split("-", 1)[0] for path in md_files}
    if len(saved_ids) != len(md_files):
        raise ValueError("Duplicate article IDs in input")
    return md_files, sources, saved_ids


def main(*, dry_run=False, seen_ids=None) -> dict[str, Any]:
    """Compare this scrape with Gemini, independent of earlier runner disks."""
    load_dotenv(ROOT_DIR / ".env")
    _ensure_api_key()
    md_files, sources, saved_ids = _load_snapshot(allow_empty=bool(seen_ids))
    workers = max(1, int(os.getenv("UPLOAD_WORKERS") or DEFAULT_UPLOAD_WORKERS))
    settings = UploadSettings(
        max_tokens_per_chunk=int(os.getenv("MAX_TOKENS_PER_CHUNK") or MAX_TOKENS_PER_CHUNK),
        max_overlap_tokens=int(os.getenv("MAX_OVERLAP_TOKENS") or MAX_OVERLAP_TOKENS),
        poll_interval=float(os.getenv("POLL_INTERVAL_SECONDS") or DEFAULT_POLL_INTERVAL_SECONDS),
        poll_timeout=float(os.getenv("POLL_TIMEOUT_SECONDS") or DEFAULT_POLL_TIMEOUT_SECONDS),
    )
    started_at = _utc_now()
    client = genai.Client()
    store_name = resolve_store_name(client, create=not dry_run)
    remote = _remote_index(client, store_name) if store_name else {}
    counts = {"added": 0, "updated": 0, "skipped": 0, "failed": 0}
    embedded_chunks = pending_cleanup = 0
    retry_ids = []

    def run_item(path: Path) -> tuple[str, int, int]:
        article_id = path.stem.split("-", 1)[0]
        try:
            return _sync_single_file(
                path, client=client, store_name=store_name,
                versions=remote.get(article_id, []), dry_run=dry_run, source=sources.get(path.stem, {}), settings=settings
            )
        except Exception as exc:
            print(f"[FAIL] {path.name}: {type(exc).__name__}")
            return "failed", 0, 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, result in zip(md_files, pool.map(run_item, md_files)):
            status, chunks, remaining = result
            if status == "failed" or remaining:
                retry_ids.append(path.stem.split("-", 1)[0])
            counts[status] += 1
            embedded_chunks += chunks
            pending_cleanup += remaining

    removed = 0
    if seen_ids and not retry_ids and remote:
        # A full enumeration includes drafts and empty articles omitted from Markdown.
        unavailable = seen_ids - saved_ids
        removed, deferred = prune_missing(client, remote, saved_ids, dry_run, unavailable)
        pending_cleanup += len(deferred)
        retry_ids.extend(deferred)
    finished_at = _utc_now()
    files_embedded = 0 if dry_run else counts["added"] + counts["updated"]
    run_status = "partial_failure" if counts["failed"] or pending_cleanup else "success"
    store = client.file_search_stores.get(name=store_name) if store_name else None

    print("\n--- Embedding Summary ---")
    print("Preview only" if dry_run else f"Store: {store.name}")
    print(f"Removed:                  {removed}")
    print(f"Added:                    {counts['added']}")
    print(f"Updated:                  {counts['updated']}")
    print(f"Skipped:                  {counts['skipped']}")
    print(f"Failed:                   {counts['failed']}")
    print(f"Pending cleanup:          {pending_cleanup}")
    print(f"Files embedded this run:  {files_embedded}")
    print(f"Chunks embedded (est.):   {embedded_chunks}")

    return {
        "started_at": started_at,
        "finished_at": finished_at,
        "status": run_status,
        "pending_cleanup": pending_cleanup,
        "retry_article_ids": retry_ids,
        "store_name": store_name,
        "removed": removed,
        "store_display_name": store.display_name if store else "",
        "added": counts["added"],
        "updated": counts["updated"],
        "skipped": counts["skipped"],
        "failed": counts["failed"],
        "files_embedded": files_embedded,
        "chunks_embedded": embedded_chunks,
        "active_documents_count": store.active_documents_count if store else 0,
        "size_bytes": store.size_bytes if store else 0,
    }


if __name__ == "__main__":
    main()
