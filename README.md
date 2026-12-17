# OptiBot

A Python CLI that answers OptiSigns questions with Gemini File Search and cites the source article.

**399 articles synced.** The [upload](docs/upload-report.json) added 368 files and skipped 31. The [next run](https://github.com/wokovn/Take-home/actions/runs/49966083890) skipped all 399 with zero failures.

[![CLI demo showing the answer to “How do I add a YouTube video?” with its source and examples of unrelated questions](docs/youtube-check.png)](docs/youtube-check.png)

## Try it locally

Use a Python 3.12 virtual environment. Preview 30 articles as Markdown without an API key.

```sh
python -m pip install -r requirements.txt
python main.py scrape --limit 30
```

To run the assistant, copy [`.env.sample`](.env.sample) to `.env` and set `GEMINI_API_KEY`. The first sync creates a store and uploads Markdown via the Gemini API.

```sh
python main.py
python main.py ask "How do I add a YouTube video?"
```

## Daily sync

[GitHub Actions (job logs)](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml) runs [the Docker job](docs/sync.md) daily at 04:30 Vietnam time. It compares article IDs and Markdown hashes with Gemini metadata to upload only new or changed files.

We use **400-token chunks** to keep procedures focused. A **50-token overlap** kept 99.7% of list lines intact in a [local simulation](docs/sync.md#why-400-tokens-with-50-overlap). Chunk counts are estimates.
