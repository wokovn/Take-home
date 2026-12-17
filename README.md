# OptiBot

Stateless Zendesk-to-Gemini File Search sync and grounded support CLI (**Gemini 3.5 Flash-Lite**) with hash-based delta updates and verified `Article URL:` citations.

[**Daily job logs**](https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml) · [Upload report](https://github.com/wokovn/Take-home/blob/main/docs/upload-report.json) · [Benchmark results](https://github.com/wokovn/Take-home/blob/main/docs/benchmark.md) · [Recorded answers](https://github.com/wokovn/Take-home/blob/main/docs/benchmark-answers.json) · [Docker setup](https://github.com/wokovn/Take-home/blob/main/docs/sync.md)

[![Sample CLI session with a cited YouTube answer and out-of-scope questions](docs/youtube-check.png)](docs/youtube-check.png)

## Run locally

Use Python 3.12 in a virtual environment. The first two commands need no API key.

```sh
python -m pip install -r requirements.txt
python main.py scrape --limit 30    # Preview Markdown in scrape/data/markdown/
```

Copy [`.env.sample`](.env.sample) to `.env` and set `GEMINI_API_KEY`. The next commands use the Gemini API and may incur charges.

```sh
python main.py                      # Sync the full Help Center to File Search
python main.py ask "How do I add a YouTube video?"
```

## Daily sync

- **Daily job logs:** https://github.com/wokovn/Take-home/actions/workflows/daily-sync.yml (latest run: [#49985939757](https://github.com/wokovn/Take-home/actions/runs/49985939757); sign in to GitHub and click a completed run to view full logs, summary counts, and the JSON artifact).
- Scheduled at 04:30 Vietnam time via [daily-sync.yml](.github/workflows/daily-sync.yml), comparing article IDs, Markdown hashes, and timestamps. A full sync added 368 files and skipped 31 ([report](https://github.com/wokovn/Take-home/blob/main/docs/upload-report.json)); the [next run](https://github.com/wokovn/Take-home/actions/runs/49966083890) skipped all 399.

In simulation, **400-token chunks with 50-token overlap** kept 99.7% of list lines intact and used 35% fewer estimated chunks than 256/40. [Compare all 25 settings](https://github.com/wokovn/Take-home/blob/main/docs/chunk-comparison.csv).
