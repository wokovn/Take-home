"""Unit tests for Zendesk pagination, backoff retries, slugging, and HTML-to-Markdown cleanup."""

import hashlib
import json
from unittest.mock import Mock

import pytest
import requests

import scrape.main as scrape_mod
from scrape.main import clean_html, slugify


@pytest.mark.parametrize(("title", "slug"), [
    ("How to Use OptiSigns Trash!", "how-to-use-optisigns-trash"),
    ("  ---Hello,,,   World!!!---  ", "hello-world"),
    ("", "article"),
    ("   !@#$%^&*()_+-=   ", "article"),
    ("日本語 ガイド 🚀", "article"),
    ("Café & Résumé Guide", "caf-r-sum-guide"),
])
def test_slugify(title, slug):
    assert slugify(title) == slug


def test_slug_length_boundary():
    limit = 80
    assert slugify("a" * limit) == "a" * limit
    prefix = "a" * (limit - 1)
    assert slugify(prefix + " word") == prefix


class TestCleanHtml:
    def test_preserves_headings_formatting_links_lists_and_tables(self):
        html = """
        <h2>Setup Guide</h2>
        <p>Use <strong>OptiSigns</strong> with <a href="https://example.com">docs</a>.</p>
        <ul><li>First</li><li>Second</li></ul>
        <table>
            <tr><td>Col A</td><td>Col B</td></tr>
            <tr><td>Val 1</td><td>Val 2</td></tr>
        </table>
        """
        result = clean_html(html)

        assert "## Setup Guide" in result
        assert "**OptiSigns**" in result
        assert "[docs](https://example.com)" in result
        assert "First" in result and "Second" in result
        assert "| Col A | Col B |" in result
        assert "| Val 1 | Val 2 |" in result


    @pytest.mark.parametrize("noise", [
        "<nav><script>x</script>menu</nav>", "<div class='ad'>Sale</div>",
        "<div id='SIDEBAR'>Menu</div>", "<!-- comment -->", "<img src='x'>",
        "<h2>Related Articles</h2>noise<h3>More</h3><p>link</p>",
    ])
    def test_cleaning_keeps_next_section(self, noise):
        assert clean_html(noise + "<h2>Help</h2><p>Text</p>") == "## Help\n\nText"

    def test_relative_links_and_code(self):
        result = clean_html('<a href="../guide">Read</a><pre><code>print(1)</code></pre>')
        assert "[Read](../guide)" in result
        assert "```" in result and "print(1)" in result


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(scrape_mod, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(scrape_mod, "MD_DIR", tmp_path / "markdown")
    monkeypatch.delenv("MAX_ARTICLES", raising=False)
    return tmp_path


def article(i, **fields):
    return dict(id=i, title="Guide", html_url=f"https://support.optisigns.com/hc/en-us/articles/{i}",
                body="<p>Text</p>", updated_at="2026-01-01") | fields


@pytest.mark.parametrize("limit,count,full", [(None, 4, True), (1, 4, False), (None, 5, False)])
def test_snapshot_requires_complete_pagination(data, monkeypatch, limit, count, full):
    pages = {
        scrape_mod.URL: dict(articles=[article(1), article(2, draft=True)], next_page="next", count=count),
        "next": dict(articles=[article(3, body=""), article(4)], next_page=None, count=count),
    }
    monkeypatch.setattr(scrape_mod, "fetch_page", lambda url, params: pages[url])
    result = scrape_mod.main(limit)
    assert result["full_scan"] is full
    assert result["seen_ids"] == ({"1"} if limit else {"1", "2", "3", "4"})
    assert result["saved"] == (1 if limit else 2)
    md = (data / "markdown/1-guide.md").read_text()
    assert md == "# Guide\n\nArticle URL: " + article(1)["html_url"] + "\n\nText\n"
    snapshot = json.loads((data / "source.json").read_text())
    assert snapshot["1-guide"]["checksum"] == hashlib.sha256(md.encode()).hexdigest()


def test_retry_after_and_retry_limit(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(scrape_mod.time, "sleep", sleep)
    busy = Mock(status_code=429, headers={"Retry-After": "7"})
    busy.raise_for_status.side_effect = requests.HTTPError()
    ok = Mock(status_code=200)
    ok.json.return_value = {"articles": []}
    get = Mock(side_effect=[busy, ok, busy])
    monkeypatch.setattr(requests, "get", get)
    assert scrape_mod.fetch_page("url") == {"articles": []}
    sleep.assert_called_once_with(7)
    with pytest.raises(requests.HTTPError):
        scrape_mod.fetch_page("url", max_retries=0)


def test_cosmetic_html_changes_do_not_rewrite_markdown(data, monkeypatch):
    page = dict(articles=[article(1)], next_page=None, count=1)
    monkeypatch.setattr(scrape_mod, "fetch_page", lambda url, params: page)
    first = scrape_mod.main()
    path = data / "markdown/1-guide.md"
    modified = path.stat().st_mtime_ns
    page["articles"][0].update(body="<nav>New</nav><p>Text</p>", updated_at="2026-02-01")
    second = scrape_mod.main()
    assert first["articles"][0]["checksum"] == second["articles"][0]["checksum"]
    assert path.stat().st_mtime_ns == modified
    raw = data / "raw/1-guide.html"
    assert raw.read_text() == "<nav>New</nav><p>Text</p>"
    assert second["articles"][0]["updated_at"] == "2026-02-01"
    page["articles"][0].update(title="New")
    scrape_mod.main()
    assert not raw.exists()
    assert not path.exists() and (path.parent / "1-new.md").is_file()


def test_code_block_line_endings_are_stable():
    assert clean_html("<pre>one\r\ntwo</pre>") == clean_html("<pre>one\ntwo</pre>")
