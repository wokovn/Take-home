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

[Run history and logs](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml) · daily at 02:17 UTC or manually. Set the two Gemini variables above as repository secrets. Each run publishes a summary and a JSON artifact for 30 days. Run the same container locally with `docker build -t kb-sync .` and `docker run --rm --env-file .env kb-sync`.

- **Scrape** saves one file per article in `scrape/data/markdown/` locally or `/app/data/markdown/` in Docker. Original HTML is kept in the adjacent raw directory. The snapshot tracks timestamps, but timestamp-only edits skip embedding. Runner files are temporary.
- **Upload** compares article IDs and SHA-256 hashes with Gemini metadata. Only new or changed documents are embedded. Chunks of 400 tokens keep retrieval focused on a procedure, with 50 tokens of overlap for steps crossing a boundary. Chunk counts are local estimates.
- **Recovery** verifies each replacement is active before deleting its predecessor. Reruns retry cleanup. Only a successful full sync can remove missing articles, after checking the listing count and confirming each missing ID with a Zendesk RecordNotFound response. Use one writer per store.
- **Logs** include added, updated, skipped, removed, failed and retry IDs. Failures exit nonzero. Local reports live in `scrape/data/logs/`.

## Sample CLI conversation

![YouTube instructions with a source link and two out-of-scope refusals](docs/youtube-check.png)
