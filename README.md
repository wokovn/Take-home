# Support knowledge base sync

Turn public Zendesk articles into Markdown, sync changes to Gemini File Search and answer support questions with source links.

## Run locally

Use Python 3.12 in a virtual environment. Run `python -m pip install -r requirements.txt`, copy `.env.sample` to `.env` and set `GEMINI_API_KEY`. Optionally set `GEMINI_FILE_SEARCH_STORE_NAME` to an existing store. Otherwise the first sync creates a store and subsequent commands find it by display name.

```sh
python main.py scrape --limit 30   # HTML to Markdown only
python main.py upload              # Sync the last scrape
python main.py --dry-run           # Full scrape and preview, no Gemini writes
python main.py                     # Full scrape and sync
python main.py chat                # Ask after the full sync
python -m pytest -q
```

## Daily job

[Cron workflow](.github/workflows/daily-sync.yml) · [Scheduled runs](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml?query=event%3Aschedule) · [All runs and logs](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml)

GitHub Actions runs the container daily at 02:17 UTC or on manual dispatch. Set both Gemini variables above as repository secrets. Each run publishes a summary and a JSON artifact for 30 days. To reproduce locally, run `docker build -t kb-sync .` then `docker run --rm --env-file .env kb-sync`.

The [local upload report](docs/upload-report.json) shows 368 new files, 31 unchanged and an estimated 1,309 new chunks. The [manual Actions run](https://github.com/wokovn/Take-home/actions/runs/49966083890) then skipped all 399 files with zero failures.

- **Scrape** saves one file per article in `scrape/data/markdown/` locally or `/app/data/markdown/` in Docker. Original HTML is kept in the adjacent raw directory. The snapshot tracks timestamps, but timestamp-only edits skip embedding. Runner files are temporary.
- **Upload** compares article IDs and SHA-256 hashes with Gemini metadata. New uploads carry a source tag. Older documents are matched by article ID, OptiSigns URL, slug and checksum metadata. Chunks of 400 tokens keep retrieval focused on a procedure, with 50 tokens of overlap for steps crossing a boundary. Chunk counts are local estimates.
- **Recovery** verifies each replacement is active before deleting its predecessor. Reruns retry cleanup. Only a successful full sync can remove missing articles, after checking the listing count and confirming each missing ID with a Zendesk RecordNotFound response. Drafts and empty articles require an individual lookup confirming withdrawal. Ambiguous responses keep the old version and flag a retry. Use one writer per store.
- **Logs** include added, updated, skipped, removed, failed and retry IDs. Failures exit nonzero. Local reports live in `scrape/data/logs/`.

## Optional chunk comparison

After a full scrape, run `python -m scripts.eval_chunking` for offline estimates. Adding `--mode online` uses the Gemini API and temporary stores. It checks expected article IDs, topic words, formatting and refusals. Review the printed answers against the guides for factual accuracy.

## Sample CLI conversation

![YouTube instructions with a source link and two out-of-scope refusals](docs/youtube-check.png)
