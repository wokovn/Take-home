"""CLI entrypoint orchestrating scraping, delta vector upload, run logging, and OptiBot Q&A."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

from assistant.main import ask_once, main as run_chat
from scrape.main import main as run_scrape
from vector_upload.main import main as run_upload

# Default paths follow DATA_DIR so container volume mounts share markdown, and logs.
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR") or (ROOT_DIR / "scrape" / "data"))
LOGS_DIR = DATA_DIR / "logs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_run_artifacts(summary: dict[str, Any]) -> None:
    """Write human-readable and JSON run summaries for local inspection and job artifacts."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    lines = [
        f"Run Timestamp:   {summary['finished_at']}",
        f"Dry run:         {summary.get('dry_run', False)}",
        f"Removed:         {summary.get('removed', 0)}",
        f"Status:          {summary['status']}",
        f"Step:            {summary['step']}",
        f"Store:           {summary.get('store_name', '')}",
        f"Scraped:         {summary.get('scraped', 0)}",
        f"Added:           {summary.get('added', 0)}",
        f"Updated:         {summary.get('updated', 0)}",
        f"Skipped:         {summary.get('skipped', 0)}",
        f"Failed:          {summary.get('failed', 0)}",
        f"Pending cleanup: {summary.get('pending_cleanup', 0)}",
        f"Files Embedded:  {summary.get('files_embedded', 0)}",
        f"Est. chunks:     {summary.get('chunks_embedded', 0)}",
    ]
    log_text = "\n".join(lines) + "\n"
    json_text = json.dumps(summary, indent=2) + "\n"

    # Overwrite latest.* for a stable local path and keep a timestamped archive per run.
    (LOGS_DIR / "latest.log").write_text(log_text, encoding="utf-8")
    (LOGS_DIR / "latest.json").write_text(json_text, encoding="utf-8")
    (LOGS_DIR / f"run-{stamp}.json").write_text(json_text, encoding="utf-8")
    (LOGS_DIR / f"run-{stamp}.log").write_text(log_text, encoding="utf-8")


def main() -> None:
    """Parse CLI arguments and run the requested pipeline step (default: scrape + upload)."""
    parser = argparse.ArgumentParser(description="OptiSigns scraper, uploader, and OptiBot assistant")
    parser.add_argument(
        "step",
        nargs="?",
        default="all",
        choices=["all", "scrape", "upload", "chat", "ask"],
        help="Command to run (default: all = scrape + upload)",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask OptiBot (used with 'ask')",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of articles to scrape (e.g. --limit 30 for testing)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview remote changes without writing to Gemini")
    args = parser.parse_args()
    if args.dry_run and args.step not in ("all", "upload"):
        parser.error("--dry-run requires all or upload")
    if args.limit is not None and (args.limit < 1 or args.step not in ("all", "scrape")):
        parser.error("--limit requires a positive article count with all or scrape")

    started_at = _utc_now()

    if args.step in ("all", "scrape", "upload"):
        summary = {"started_at": started_at, "step": args.step, "status": "failed"}
        summary["dry_run"] = args.dry_run
        seen_ids = None
        try:
            if args.step in ("all", "scrape"):
                scrape_result = run_scrape(limit=args.limit) if args.limit is not None else run_scrape()
                summary["scraped"] = scrape_result["saved"]
                summary["full_scan"] = scrape_result["full_scan"]
                if args.step == "all" and not scrape_result["limited"] and not summary["full_scan"]:
                    raise RuntimeError("Incomplete Zendesk article list. Remote sync cancelled.")
                if summary["full_scan"]:
                    seen_ids = scrape_result["seen_ids"]
            if args.step in ("all", "upload"):
                upload_result = run_upload(dry_run=args.dry_run, seen_ids=seen_ids)
                summary["store_name"] = upload_result.get("store_name", "")
                summary["retry_article_ids"] = upload_result.get("retry_article_ids", [])
                for key in ("added", "updated", "skipped", "removed", "failed",
                            "pending_cleanup", "active_documents_count", "files_embedded", "chunks_embedded"):
                    summary[key] = upload_result.get(key, 0)
            incomplete = summary.get("failed") or summary.get("pending_cleanup")
            summary["status"] = "partial_failure" if incomplete else "success"
        except Exception as exc:
            summary["error_type"] = type(exc).__name__
            raise
        finally:
            summary["finished_at"] = _utc_now()
            _write_run_artifacts(summary)
        if incomplete:
            raise SystemExit(1)

    if args.step == "chat":
        run_chat()

    # Join trailing tokens so unquoted questions work cleanly on the CLI.
    if args.step == "ask":
        question_text = " ".join(args.question).strip()
        if not question_text:
            parser.error('Please provide a question, e.g.: python main.py ask "How does Trash work?"')
        ask_once(question_text)


if __name__ == "__main__":
    main()
