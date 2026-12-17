"""Assistant contract and grounding behavior."""
from datetime import datetime
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

import assistant.main as bot
from vector_upload.delta import SOURCE
from vector_upload.main import DOCUMENT_PAGE_SIZE

URL = "https://support.optisigns.com/hc/en-us/articles/"
URLS = {str(i): URL + str(i) for i in range(5)}


def answer(text, titles=("1",), indices=None):
    chunks = [Obj(retrieved_context=Obj(title=t)) for t in titles]
    supports = None if indices is None else [Obj(grounding_chunk_indices=indices)]
    metadata = Obj(grounding_chunks=chunks, grounding_supports=supports)
    client = Mock()
    client.models.generate_content.return_value = Obj(text=text, candidates=[Obj(grounding_metadata=metadata)])
    result = bot.ask_optibot("How?", client, "store", "gemini-2.5-flash", URLS)
    config = client.models.generate_content.call_args.kwargs["config"]
    assert "For mixed requests" in client.models.generate_content.call_args.kwargs["contents"]
    assert config.system_instruction == bot.SYSTEM_PROMPT
    assert config.tools[0].file_search.file_search_store_names == ["store"]
    return result


def test_flash_lite_default_uses_minimal_thinking(monkeypatch):
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    config = bot._build_thinking_config(bot.DEFAULT_MODEL)
    assert bot.DEFAULT_MODEL == "gemini-3.5-flash-lite"
    assert config.thinking_level == "MINIMAL"
    assert config.thinking_budget is None


def test_prompt():
    assert bot.SYSTEM_PROMPT == (
        "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
        "• Tone: helpful, factual, concise.\n"
        "• Only answer using the uploaded docs.\n"
        "• Max 5 bullet points; else link to the doc.\n"
        '• Cite up to 3 "Article URL:" lines per reply.'
    )


@pytest.mark.parametrize("label", ["Article URL:", "**Article URL**:", "article url:", "**Article URL:**"])
def test_replaces_invented_urls_with_supported_chunks_only(label):
    result = answer(f"Open Apps.\n{label} https://example.org/fake", ["0", "1"], [1])
    assert result == f"Open Apps.\n\nArticle URL: {URL}1"


def test_inline_url_cannot_bypass_source_validation():
    result = answer("Go to [Apps](https://example.org/fake).\n* Article URL: https://example.org/wrong")
    assert result == f"Go to Apps.\n\nArticle URL: {URL}1"


def test_deduplicates_and_caps_citations():
    assert answer("Steps", "11234").splitlines()[2:] == [f"Article URL: {URL}{n}" for n in "123"]


@pytest.mark.parametrize("titles,indices", [([], None), (["1"], []), (["1"], [8]), (["unknown"], None)])
def test_unverified_answer_is_refused(titles, indices):
    assert answer("Made up", titles, indices) == bot.OUT_OF_SCOPE_REPLY


def test_long_answer_keeps_direct_answer_and_five_steps():
    intro = "No. You still need to paste the signage URL manually."
    steps = [f"{n}) Step {n}" for n in range(1, 7)]
    body = "\n".join([intro, *steps])
    reply = answer(body)
    assert reply.startswith("\n".join([intro, *steps[:5]]))
    assert "Step 6" not in reply and "remaining steps" in reply
    assert reply.endswith("Article URL: " + URLS["1"])
    assert answer("- Step\n" * 5).count("- Step") == 5


def test_nested_details_keep_their_parent_and_final_step():
    body = "1. Open Apps\n2. YouTube\n   - URL required\n   - Name optional\n3. Save\n4. Assign"
    reply = answer(body)
    assert bot.count_bullets(reply) == 4
    assert all(part in reply for part in ("URL required", "Name optional", "4. Assign"))
    assert "remaining steps" not in reply


def test_code_block_is_not_cut_as_a_list():
    body = "Send this payload:\n~~~yaml\n" + "- value\n" * 6 + "~~~\n* Submit"
    assert bot.count_bullets(body) == 1
    assert answer(body).startswith(body)


def document(name="store/documents/1", source=SOURCE, url=URLS["1"]):
    meta = {"article_url": url, "article_id": "1", "source": source}
    return Obj(name=name, state="STATE_ACTIVE", display_name="1-guide",
               custom_metadata=[Obj(key=k, string_value=v) for k, v in meta.items()])


def test_fresh_chat_finds_existing_store_without_creating_one(monkeypatch):
    monkeypatch.setattr(bot, "load_dotenv", Mock())
    monkeypatch.delenv("GEMINI_FILE_SEARCH_STORE_NAME", raising=False)
    monkeypatch.setenv("GEMINI_STORE_DISPLAY_NAME", "support")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "15")
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(bot.genai, "Client", factory)
    stores = client.file_search_stores
    stores.list.return_value = []
    with pytest.raises(ValueError, match="Run python main.py"):
        bot.create_session()
    stores.list.return_value = [Obj(display_name="support", name="existing")]
    stores.documents.list.return_value = [document()]
    _, name, _, urls = bot.create_session()
    assert name == "existing" and urls == {"1-guide": URLS["1"], "store/documents/1": URLS["1"]}
    options = factory.call_args.kwargs["http_options"]
    assert options.timeout == 15000 and options.retry_options.attempts == 1
    stores.create.assert_not_called()


def test_refusal_uses_model_decision_not_phrases():
    supported = "If you can't find a file, check Trash."
    assert answer(supported).startswith(supported)
    assert answer(bot.NO_ANSWER) == bot.OUT_OF_SCOPE_REPLY


def test_reject_foreign_ambiguous_and_wrong_article_sources():
    other = document("store/documents/2", source="other")
    assert bot.load_article_urls([document(), other]) == {"store/documents/1": URLS["1"]}
    assert not bot.load_article_urls([document(url=URLS["2"])])
    assert not bot.load_article_urls([document(url="https://example.org/1")])
    assert answer("Mixed", ["1", "unknown"], [0, 1]) == bot.OUT_OF_SCOPE_REPLY


def test_unknown_document_cannot_borrow_trusted_title():
    ctx = Obj(title="1-guide", document_name="foreign", text="Article URL: " + URLS["1"])
    gm = Obj(grounding_chunks=[Obj(retrieved_context=ctx)])
    response = Obj(candidates=[Obj(grounding_metadata=gm)])
    assert bot.extract_cited_urls(response, bot.load_article_urls([document()])) == []


def test_chat_recovers_after_timeout(monkeypatch, capsys):
    monkeypatch.setattr(bot, "create_session", lambda: ())
    monkeypatch.setattr("builtins.input", Mock(side_effect=["first", "second", "exit"]))
    monkeypatch.setattr(bot, "ask_optibot", Mock(side_effect=[bot.httpx2.ReadTimeout("private"), "Recovered"]))
    bot.main()
    output = capsys.readouterr().out
    assert "timed out" in output and "Recovered" in output and "private" not in output


def test_ask_returns_safe_nonzero_error(monkeypatch):
    monkeypatch.setattr(bot, "create_session", Mock(side_effect=bot.errors.APIError(429, {"message": "private"})))
    with pytest.raises(SystemExit, match="quota") as error:
        bot.ask_once("Hello")
    assert "private" not in str(error.value)


def store_snapshot(
    name="fileSearchStores/store-1",
    updated="2026-12-17T00:00:00+00:00",
    active=1,
    pending=None,
    failed=None,
    size_bytes=1234,
):
    return Obj(
        name=name,
        update_time=datetime.fromisoformat(updated),
        active_documents_count=active,
        pending_documents_count=pending,
        failed_documents_count=failed,
        size_bytes=size_bytes,
    )


def _setup_session_env(monkeypatch, tmp_path, store_name="fileSearchStores/store-1"):
    monkeypatch.setattr(bot, "load_dotenv", Mock())
    monkeypatch.setattr(bot, "URL_CACHE_PATH", tmp_path / "url-map-cache.json")
    monkeypatch.setenv("GEMINI_FILE_SEARCH_STORE_NAME", store_name)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = Mock()
    monkeypatch.setattr(bot.genai, "Client", Mock(return_value=client))
    return client


def test_create_session_uses_max_page_size_and_reuses_valid_cache(monkeypatch, tmp_path):
    client = _setup_session_env(monkeypatch, tmp_path)
    stores = client.file_search_stores
    stores.get.return_value = store_snapshot()
    stores.documents.list.return_value = [document()]

    _, _, _, first_urls = bot.create_session()
    assert first_urls == {"1-guide": URLS["1"], "store/documents/1": URLS["1"]}
    stores.documents.list.assert_called_once_with(
        parent="fileSearchStores/store-1",
        config={"page_size": DOCUMENT_PAGE_SIZE},
    )

    stores.documents.list.reset_mock()
    _, _, _, cached_urls = bot.create_session()
    assert cached_urls == first_urls
    stores.documents.list.assert_not_called()


def test_create_session_refreshes_cache_when_store_changes(monkeypatch, tmp_path):
    client = _setup_session_env(monkeypatch, tmp_path)
    stores = client.file_search_stores
    stores.get.return_value = store_snapshot(updated="2026-12-17T00:00:00+00:00", active=1)
    stores.documents.list.return_value = [document()]
    bot.create_session()

    updated_doc = document(name="store/documents/2", url=URLS["2"])
    updated_doc.display_name = "2-guide"
    updated_doc.custom_metadata[1].string_value = "2"
    stores.get.return_value = store_snapshot(updated="2026-12-17T01:00:00+00:00", active=2)
    stores.documents.list.return_value = [document(), updated_doc]

    _, _, _, refreshed_urls = bot.create_session()
    assert refreshed_urls["2-guide"] == URLS["2"]
    assert stores.documents.list.call_count == 2


def test_create_session_skips_cache_while_documents_pending_or_cache_corrupt(monkeypatch, tmp_path):
    client = _setup_session_env(monkeypatch, tmp_path)
    stores = client.file_search_stores
    cache_path = tmp_path / "url-map-cache.json"
    cache_path.write_text("{not valid json", encoding="utf-8")
    stores.get.return_value = store_snapshot(pending=1)
    stores.documents.list.return_value = [document()]

    _, _, _, urls = bot.create_session()
    assert urls == {"1-guide": URLS["1"], "store/documents/1": URLS["1"]}
    stores.documents.list.assert_called_once()

    stores.documents.list.reset_mock()
    bot.create_session()
    stores.documents.list.assert_called_once()
