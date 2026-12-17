"""Benchmark chunking strategies offline (local distribution) or online (Gemini File Search)."""

import argparse
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

from dotenv import load_dotenv
from google import genai

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assistant.main import DEFAULT_MODEL, OUT_OF_SCOPE_REPLY, ask_optibot
from vector_upload.main import estimate_chunks, estimate_tokens, extract_article_url

# Candidate (max_tokens_per_chunk, max_overlap_tokens) pairs for A/B chunking tests.
DEFAULT_CONFIGS: list[tuple[int, int]] = [
    (256, 40),
    (400, 50),
    (512, 80),
]
# Rubric limits mirrored from OptiBot's system prompt for automated reply scoring.
MAX_BULLETS = 5
MAX_CITATIONS = 3
DEFAULT_MAX_EVAL_FILES = 15
POLL_INTERVAL_SECONDS = 1.5
POLL_TIMEOUT_SECONDS = 120.0

# Gold evaluation queries covering in-scope OptiSigns guides and one out-of-scope refusal.
EVAL_QUESTIONS: list[dict[str, Any]] = [
    {"question": "How do I add a YouTube video?",
     "article_id": "360051014713", "keyword": "youtube"},
    {"question": "How do I restore deleted content using Trash?",
     "article_id": "58353855836307", "keyword": "trash"},
    {"question": "How do I connect Microsoft Teams Rooms to OptiSigns?",
     "article_id": "52350277262483", "keyword": "teams"},
    {"question": "How do inbound webhook datasources work in Designer?",
     "article_id": "55719322614803", "keyword": "webhook"},
    {"question": "What is the recipe for baking sourdough bread?", "article_id": None, "keyword": ""},
]

_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-*•]|\d+[.)])\s+")
_CITATION_RE = re.compile(r"(?im)^Article URL:\s*(\S+)")
_ARTICLE = re.compile(r"https://support\.optisigns\.com/hc/en-us/articles/(\d+)(?:-[^\s/?#]+)?")


def score_reply(reply: str, *, article_id: str | None, keyword: str = "") -> dict[str, Any]:
    """Check citation identity, topic and format. This cannot establish factual accuracy."""
    bullets = len(_BULLET_RE.findall(reply))
    urls = _CITATION_RE.findall(reply)
    matches = [_ARTICLE.fullmatch(url) for url in urls]
    body = _CITATION_RE.sub("", reply).strip()
    refusal = body == OUT_OF_SCOPE_REPLY
    if article_id:
        passed = (bool(body) and not refusal and bullets <= MAX_BULLETS
                  and 1 <= len(urls) <= MAX_CITATIONS and all(matches)
                  and any(m.group(1) == article_id for m in matches)
                  and keyword.casefold() in body.casefold())
    else:
        passed = reply.strip() == OUT_OF_SCOPE_REPLY
    return {"passed": passed, "bullets": bullets, "citations": len(urls), "refusal": refusal}


def evaluate_offline(md_dir: Path, configs: list[tuple[int, int]] = DEFAULT_CONFIGS) -> list[dict[str, Any]]:
    """Compute local token and chunk statistics across markdown files for each chunk config."""
    md_files = sorted(md_dir.glob("*.md"))
    texts = [p.read_text(encoding="utf-8") for p in md_files]
    token_counts = [estimate_tokens(t) for t in texts]

    results: list[dict[str, Any]] = []
    # Compute local chunk distribution per candidate config without calling the Gemini API.
    for max_tokens, overlap in configs:
        chunks_per_file = [
            estimate_chunks(t, max_tokens_per_chunk=max_tokens, max_overlap_tokens=overlap)
            for t in texts
        ]
        results.append(
            {
                "max_tokens": max_tokens,
                "overlap": overlap,
                "files": len(md_files),
                "total_tokens": sum(token_counts),
                "total_chunks": sum(chunks_per_file),
                "median_chunks": statistics.median(chunks_per_file) if chunks_per_file else 0,
                "max_chunks": max(chunks_per_file) if chunks_per_file else 0,
            }
        )
    return results


def _select_sample_files(md_dir: Path, max_files: int) -> list[Path]:
    """Pick a deterministic sample prioritizing articles targeted by the evaluation gold set."""
    all_files = sorted(md_dir.glob("*.md"))
    priority_terms = ("youtube", "trash", "teams", "webhook")
    priority = [p for p in all_files if any(term in p.stem.lower() for term in priority_terms)]
    others = [p for p in all_files if p not in priority]
    targets = {q["article_id"] for q in EVAL_QUESTIONS if q["article_id"]}
    return sorted(priority + others, key=lambda p: p.stem.split("-", 1)[0] not in targets)[:max_files]


def evaluate_online(
    md_dir: Path,
    *,
    configs: list[tuple[int, int]] = DEFAULT_CONFIGS,
    max_files: int = DEFAULT_MAX_EVAL_FILES,
    model: str = DEFAULT_MODEL,
) -> list[dict[str, Any]]:
    """Create temporary isolated File Search Stores per chunking config, query gold set, and clean up."""
    load_dotenv(ROOT_DIR / ".env")
    if not os.getenv("GEMINI_API_KEY") and os.getenv("API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["API_KEY"]

    client = genai.Client()
    sample_files = _select_sample_files(md_dir, max_files)
    sample_urls = {p.stem: extract_article_url(p.read_text(encoding="utf-8")) for p in sample_files}
    missing = {q["article_id"] for q in EVAL_QUESTIONS if q["article_id"]} - {
        slug.split("-", 1)[0] for slug in sample_urls
    }
    if missing:
        raise ValueError(f"Benchmark sample missing target articles: {sorted(missing)}")
    summary_rows: list[dict[str, Any]] = []

    # Evaluate each candidate config in an isolated temporary store, then always clean up.
    for max_tokens, overlap in configs:
        store = client.file_search_stores.create(
            config={"display_name": f"eval-chunk-{max_tokens}-{overlap}-{int(time.time())}"}
        )
        try:
            url_map = sample_urls.copy()
            est_chunks = 0
            for md_path in sample_files:
                text = md_path.read_text(encoding="utf-8")
                chunks = estimate_chunks(text, max_tokens_per_chunk=max_tokens, max_overlap_tokens=overlap)
                est_chunks += chunks
                op = client.file_search_stores.upload_to_file_search_store(
                    file_search_store_name=store.name,
                    file=md_path,
                    config={
                        "display_name": md_path.stem,
                        "mime_type": "text/markdown",
                        "chunking_config": {
                            "white_space_config": {
                                "max_tokens_per_chunk": max_tokens,
                                "max_overlap_tokens": overlap,
                            }
                        },
                        "custom_metadata": [
                            {"key": "article_url", "string_value": extract_article_url(text)},
                        ],
                    },
                )
                # Poll until Gemini finishes indexing or hits the per-file timeout.
                deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
                while not op.done:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out indexing {md_path.name} after {POLL_TIMEOUT_SECONDS}s")
                    time.sleep(POLL_INTERVAL_SECONDS)
                    op = client.operations.get(op)
                if getattr(op, "error", None):
                    raise RuntimeError(f"Indexing failed for {md_path.name}: {op.error}")

                name = op.response.document_name
                if "/" not in name:
                    name = f"{store.name}/documents/{name}"
                url_map[name] = sample_urls[md_path.stem]

            passed = 0
            latencies: list[float] = []
            for item in EVAL_QUESTIONS:
                t0 = time.monotonic()
                reply = ask_optibot(item["question"], client, store.name, model, url_map)
                latencies.append(time.monotonic() - t0)
                score = score_reply(reply, article_id=item["article_id"], keyword=item["keyword"])
                print(f"{item['question']} ({score['passed']})\n{reply}\n")
                if score["passed"]:
                    passed += 1

            summary_rows.append(
                {
                    "config": f"{max_tokens}/{overlap}",
                    "files": len(sample_files),
                    "est_chunks": est_chunks,
                    "passed": f"{passed}/{len(EVAL_QUESTIONS)}",
                    "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
                }
            )
        finally:
            try:
                client.file_search_stores.delete(name=store.name, config={"force": True})
            except Exception as exc:
                print(f"[WARN] Could not delete temp store {store.name}: {exc}")

    return summary_rows


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(description="Benchmark chunking configs offline or online.")
    parser.add_argument("--mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--md-dir", type=Path, default=ROOT_DIR / "scrape" / "data" / "markdown")
    parser.add_argument("--max-files", type=int, default=DEFAULT_MAX_EVAL_FILES)
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)
    args = parser.parse_args()

    if args.mode == "offline":
        rows = evaluate_offline(args.md_dir)
        print("Config     | Files | Total Tokens | Total Chunks | Median | Max")
        print("-----------+-------+--------------+--------------+--------+----")
        for r in rows:
            print(
                f"{r['max_tokens']:>4}/{r['overlap']:<5} | {r['files']:>5} | "
                f"{r['total_tokens']:>12} | {r['total_chunks']:>12} | "
                f"{r['median_chunks']:>6} | {r['max_chunks']:>3}"
            )
    else:
        rows = evaluate_online(args.md_dir, max_files=args.max_files, model=args.model)
        print("Config  | Files | Est Chunks | Passed | Avg Latency (s)")
        print("--------+-------+------------+--------+----------------")
        for r in rows:
            print(
                f"{r['config']:<7} | {r['files']:>5} | {r['est_chunks']:>10} | "
                f"{r['passed']:<6} | {r['avg_latency_s']:>15.2f}"
            )


if __name__ == "__main__":
    main()
