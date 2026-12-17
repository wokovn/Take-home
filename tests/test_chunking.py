"""Unit tests for local token/chunk estimation and Markdown metadata helpers."""

import pytest

from vector_upload.main import estimate_chunks, estimate_tokens


class TestEstimateChunks:
    def test_empty_and_whitespace_return_zero_chunks(self):
        assert estimate_tokens("") == 0
        assert estimate_chunks("") == 0
        assert estimate_chunks("   \n\t   ") == 0

    @pytest.mark.parametrize(
        ("token_count", "expected_chunks"),
        [
            (1, 1),
            (400, 1),   # Exact MAX_TOKENS_PER_CHUNK boundary
            (401, 2),
            (750, 2),   # 400 + (400 - 50)
            (751, 3),
            (1100, 3),  # 400 + 2 * 350
            (1101, 4),
        ],
    )
    def test_boundary_token_counts(self, token_count, expected_chunks):
        text = " ".join(["word"] * token_count)
        assert estimate_chunks(text, max_tokens_per_chunk=400, max_overlap_tokens=50) == expected_chunks

    def test_markdown_urls_and_code_produce_more_tokens_than_whitespace_words(self):
        md = (
            "Article URL: https://support.optisigns.com/hc/en-us/articles/52350277262483\n"
            '```json\n{"key":"value","nested":[1,2,3]}\n```\n'
        )
        assert estimate_tokens(md) > len(md.split())
