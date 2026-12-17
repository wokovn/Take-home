"""Unit tests for the offline/online chunking benchmark scoring and sampling helpers."""

from assistant.main import OUT_OF_SCOPE_REPLY
from scripts.eval_chunking import _select_sample_files, evaluate_offline, score_reply


class TestScoreReply:
    def test_passes_valid_grounded_reply_with_citations_and_bullet_limit(self):
        reply = (
            "- Open Files/Assets in OptiSigns.\n"
            "- Click Apps and choose YouTube.\n"
            "- Paste the YouTube video URL and save.\n\n"
            "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
        )
        result = score_reply(reply, article_id="360051014713", keyword="youtube")
        assert result["passed"] is True
        assert result["bullets"] == 3
        assert result["citations"] == 1

    def test_rejects_wrong_source_and_unrelated_body(self):
        for body, url in [("YouTube", "https://example.org/360051014713"),
                          ("YouTube", "https://support.optisigns.com/hc/en-us/articles/3600510147130"),
                          ("Pizza", "https://support.optisigns.com/hc/en-us/articles/360051014713-YouTube")]:
            reply = f"{body}\nArticle URL: {url}"
            assert not score_reply(reply, article_id="360051014713", keyword="youtube")["passed"]

    def test_fails_when_bullets_exceed_five(self):
        reply = (
            "\n".join(f"- Step {i} YouTube" for i in range(6))
            + "\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713"
        )
        assert score_reply(reply, article_id="360051014713", keyword="youtube")["passed"] is False

    def test_passes_out_of_scope_refusal_without_citations(self):
        reply = OUT_OF_SCOPE_REPLY
        result = score_reply(reply, article_id=None)
        assert result["passed"] is True
        assert result["citations"] == 0
        assert result["refusal"] is True
        cited = reply + "\nArticle URL: https://example.com/1"
        assert score_reply(cited, article_id=None)["passed"] is False


class TestEvaluateOffline:
    def test_computes_token_and_chunk_distribution_across_configs(self, tmp_path):
        (tmp_path / "1-short.md").write_text("# Short\n\nHello world.\n", encoding="utf-8")
        (tmp_path / "2-long.md").write_text("# Long\n\n" + ("word " * 600), encoding="utf-8")

        rows = evaluate_offline(tmp_path, configs=[(256, 40), (400, 50), (512, 80)])

        assert len(rows) == 3
        assert rows[0]["files"] == 2
        assert rows[0]["total_chunks"] > rows[1]["total_chunks"] >= rows[2]["total_chunks"]


class TestSelectSampleFiles:
    def test_prioritizes_key_benchmark_articles_within_sample_size(self, tmp_path):
        for name in ["1-alpha.md", "2-beta.md", "3-youtube-video.md", "4-trash-guide.md"]:
            (tmp_path / name).write_text("# Doc\n", encoding="utf-8")

        selected = [p.name for p in _select_sample_files(tmp_path, max_files=2)]
        assert selected == ["3-youtube-video.md", "4-trash-guide.md"]
