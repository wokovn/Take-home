# OptiBot chunking benchmark

[All 25 offline settings](chunk-comparison.csv) · [Questions, answers and timings](benchmark-answers.json) · [Sync design](sync.md)

**Decision.** Keep 400 tokens with 50 tokens of overlap. Both 400/50 and 256/40 passed all six checks. Across the full corpus, 400/50 produced about 35% fewer estimated chunks than 256/40. All six settings cited the expected articles, so this sample does not establish a retrieval winner.

## Current model check

Gemini 3.5 Flash-Lite with minimal thinking answered two questions against the existing 399-article store at 400/50. It cited [the YouTube guide](https://support.optisigns.com/hc/en-us/articles/360051014713) and distinguished the required URL from the optional name (3.67 s). It declined a request for live weather in Hanoi (3.11 s). These are individual observations, not a speed comparison with the earlier model.

## Earlier experiment with Gemini 3.8 Flash

Each configuration used a separate temporary store containing the same 12 articles. We asked five support questions and one unrelated weather question once per setting with high thinking enabled. The 36 recorded responses cover YouTube, Trash, Teams Rooms, inbound webhooks and weather.

| Tokens / overlap | Expected article cited | Response checks passed | Median response time |
| --- | ---: | ---: | ---: |
| 256/40 | 5/5 | 6/6 | 14.05 s |
| 400/0 | 5/5 | 4/6 | 10.65 s |
| 400/50 | 5/5 | 6/6 | 12.70 s |
| 400/100 | 5/5 | 4/6 | 11.85 s |
| 512/50 | 5/5 | 5/6 | 13.65 s |
| 512/80 | 5/5 | 5/6 | 13.50 s |

The support checks required the expected article ID, a topic word in the answer, one to three valid citations and at most five bullets. The weather check required a refusal. All six misses involved Teams Rooms or webhooks. The CLI version tested at the time replaced long answers with a link to the correct guide. This met the five-bullet fallback rule but failed the stricter topic-word check. The current CLI keeps the introduction and up to five steps before linking to the rest. The historical results have not been rescored.

The checks do not verify every claim. Latency excludes indexing and reflects two batches of parallel runs. The default evaluation script uses a smaller set of configurations and different questions. Read the [recorded outputs](benchmark-answers.json) to inspect this experiment without calling the API.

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
import csv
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

with open("docs/chunk-comparison.csv", encoding="utf-8") as report:
    rows = list(csv.reader(report))[1:]
settings = [(int(row[0]), int(row[1])) for row in rows]
for width, overlap in settings:
    chunks = sum(estimate_chunks(text, width, overlap) for text in articles)
    split = sum(start % (width - overlap) + size > width for start, size in items)
    print(width, overlap, chunks, split, len(items))
```
