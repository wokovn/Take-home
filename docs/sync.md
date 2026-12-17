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

The scraper writes the batch filenames and Zendesk timestamps to `source.json`. Run `python main.py upload` to sync local edits in that batch. The uploader hashes the current Markdown. A fresh scrape restores the website content. Keep the snapshot so the uploader can check source dates and exclude unrelated files.

The [delta planner](../vector_upload/delta.py) compares the local checksum with active versions in Gemini. This lets a fresh runner resume without a local database. Use a dedicated store and one writer at a time. For older documents without a source tag, the planner checks the article ID, URL, filename prefix and presence of a checksum.

| Situation | What the job does |
| --- | --- |
| Local source date is older or missing and Gemini has a newer dated copy | Skip the article and leave all remote versions untouched. |
| Content changed at the same or a later source date | Upload the replacement, verify its active state, source, ID and checksum, then delete the previous version. |
| Upload timed out | Keep the old version. On the next run, list remote versions again before deciding whether another upload is needed. |
| Duplicate active copies | Keep one matching version. Retry failed cleanup on the next run. |
| Missing article | Only after a complete scan and successful file sync, check the individual Zendesk endpoint for a 404 with `RecordNotFound` before deleting. |
| Draft or empty article | Check the individual article again. Keep the indexed version and flag a retry if the response is ambiguous. |

## Chunking

See the [chunking benchmark](benchmark.md) for the 400/50 rationale, estimated chunk counts and recorded answers.

## Test the assistant and sync logic

Run `python main.py chat` for interactive questions after syncing the store. The [sample conversation](youtube-check.png) was captured in the Python CLI with Gemini File Search.

Run `python -m pytest -q` for local tests without API calls. [CI](https://github.com/wokovn/Take-home/actions/workflows/ci.yml) runs the tests and builds the Docker image.

## Inspect a run

Set `GEMINI_API_KEY` and `GEMINI_FILE_SEARCH_STORE_NAME` as GitHub Actions secrets. The [workflow](../.github/workflows/daily-sync.yml) is scheduled for 04:30 in Asia/Ho_Chi_Minh (21:30 UTC the previous day). It supports manual dispatch and [scheduled runs](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml?query=event%3Aschedule). Open a run summary for added, updated, skipped, removed and failed counts. The JSON artifact is retained for 30 days. Local reports are in `scrape/data/logs/`.

After a full scrape, `python -m scripts.eval_chunking` compares three settings offline. The optional online script uses a different sample from the published benchmark. Adding `--mode online` uses temporary Gemini stores and may incur API charges. It checks article IDs, topic words, formatting and refusals. Review the printed answers against the source articles to judge accuracy.
