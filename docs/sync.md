# How the daily sync works

## Run the container locally

Start Docker and set `GEMINI_API_KEY` in `.env`. To target an existing store, set `GEMINI_FILE_SEARCH_STORE_NAME` as well.

```sh
docker build -t kb-sync .
docker run --rm --env-file .env kb-sync
```

The container performs one full sync and exits. Add `main.py --dry-run` after `kb-sync` in the run command to preview changes without writing to Gemini.

## Run one stage at a time

- `python main.py scrape --limit 30` saves HTML, Markdown and a snapshot of this batch under `scrape/data/`. Set `DATA_DIR` to change the location. Docker uses `/app/data` by default.
- `python main.py upload` syncs the last snapshot. It does not remove articles absent from that batch.
- `python main.py --dry-run` refreshes local files and previews remote changes without writing to Gemini.
- `python main.py` runs both stages. Leave `MAX_ARTICLES` unset for a full sync.

## Decide what changes

The Zendesk article ID stays the same when a title changes. Each upload stores the ID, source, original URL, Markdown checksum, estimated chunk count and, when available, source update time. Changes to the timestamp alone do not trigger a new embedding.

The [delta planner](../vector_upload/delta.py) compares the local checksum with active versions in Gemini. This lets a fresh runner resume without a local database. Use a dedicated store and one writer at a time. For older documents without a source tag, the planner checks the article ID, URL, filename prefix and presence of a checksum.

| Situation | What the job does |
| --- | --- |
| Content changed | Upload the replacement, verify its active state, source, ID and checksum, then delete the previous version. |
| Upload timed out | Keep the old version. On the next run, list remote versions again before deciding whether another upload is needed. |
| Duplicate active copies | Keep one matching version. Retry failed cleanup on the next run. |
| Missing article | Only after a complete scan and successful file sync, check the individual Zendesk endpoint for a 404 with `RecordNotFound` before deleting. |
| Draft or empty article | Check the individual article again. Keep the indexed version and flag a retry if the response is ambiguous. |

## Why 400 tokens with 50 overlap

Many guides put a field name and its instructions on the same list line. For example, the YouTube guide explains which field is required next to the URL label. Splitting that line can separate the label from the rule.

I compared five settings on the same 399 Markdown articles. The local estimator counts words and punctuation, then slides a window through each article. A line counts as intact if at least one window contains the entire line, including the list marker.

| Max tokens | Overlap | Estimated chunks | List lines split across all windows |
| ---: | ---: | ---: | ---: |
| 256 | 40 | 2,353 | 61 |
| 400 | 0 | 1,402 | 335 |
| **400** | **50** | **1,531** | **21** |
| 400 | 100 | 1,678 | 4 |
| 512 | 80 | 1,241 | 1 |

With 400 tokens per chunk, repeating 50 tokens moves the window forward by 350 tokens. This kept 6,893 of 6,914 list lines intact. Doubling overlap to 100 preserved just 17 more lines and added 147 chunks.

The 512/80 setting produced fewer chunks and preserved more lines. I chose the smaller 400-token window to limit how much surrounding text a single match can bring into an answer. This is a design preference. The simulation cannot tell which setting gives better answers or reproduce Gemini's exact token boundaries.

The [upload report](upload-report.json) covers only the 368 newly embedded files. Its estimate of 1,309 chunks excludes the 31 files already indexed.

### Reproduce the comparison

After a full scrape, save the following as a temporary Python script at the repository root and run it in the project environment. Counts change as the Help Center evolves.

```python
import re
from vector_upload.main import MD_DIR, TOKEN_PATTERN, estimate_chunks

articles = [path.read_text(encoding="utf-8") for path in MD_DIR.glob("*.md")]
items = []
for text in articles:
    start = 0
    for line in text.splitlines():
        size = len(TOKEN_PATTERN.findall(line))
        if re.match(r"^\s*(?:\d+\.|[-*+])\s+\S", line) and size > 1:
            items.append((start, size))
        start += size

for width, overlap in [(256, 40), (400, 0), (400, 50), (400, 100), (512, 80)]:
    chunks = sum(estimate_chunks(text, width, overlap) for text in articles)
    split = sum(start % (width - overlap) + size > width for start, size in items)
    print(width, overlap, chunks, split, len(items))
```

## Test the assistant and sync logic

Run `python main.py chat` for interactive questions after syncing the store. The [sample conversation](youtube-check.png) was captured in the Python CLI with Gemini File Search.

Run `python -m pytest -q` for local tests without API calls. [CI](https://github.com/wokovn/Take-home/actions/workflows/ci.yml) runs the tests and builds the Docker image.

## Inspect a run

Set `GEMINI_API_KEY` and `GEMINI_FILE_SEARCH_STORE_NAME` as GitHub Actions secrets. The [workflow](../.github/workflows/daily-sync.yml) is scheduled for 04:30 in Asia/Ho_Chi_Minh (21:30 UTC the previous day). It supports manual dispatch and [scheduled runs](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml?query=event%3Aschedule). Open a run summary for added, updated, skipped, removed and failed counts. The JSON artifact is retained for 30 days. Local reports are in `scrape/data/logs/`.

After a full scrape, `python -m scripts.eval_chunking` compares local chunk estimates. Adding `--mode online` uses temporary Gemini stores and may incur API charges. It checks article IDs, topic words, formatting and refusals. Review the printed answers against the source articles to judge accuracy.
