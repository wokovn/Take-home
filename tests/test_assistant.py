"""Assistant contract and grounding behavior."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

import assistant.main as bot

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
    assert config.system_instruction == bot.SYSTEM_PROMPT
    assert config.tools[0].file_search.file_search_store_names == ["store"]
    return result


def test_flash_default_uses_high_thinking(monkeypatch):
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    config = bot._build_thinking_config(bot.DEFAULT_MODEL)
    assert bot.DEFAULT_MODEL == "gemini-3.8-flash"
    assert config.thinking_level == "HIGH"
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


def test_long_answer_links_to_guide():
    result = answer("- Step\n" * 6)
    assert "Step" not in result and URLS["1"] in result
    assert answer("- Step\n" * 5).count("- Step") == 5


def test_fresh_chat_finds_existing_store_without_creating_one(monkeypatch, tmp_path):
    monkeypatch.setattr(bot, "load_dotenv", Mock())
    monkeypatch.delenv("GEMINI_FILE_SEARCH_STORE_NAME", raising=False)
    monkeypatch.setenv("GEMINI_STORE_DISPLAY_NAME", "support")
    monkeypatch.setattr(bot, "MD_DIR", tmp_path)
    client = Mock()
    monkeypatch.setattr(bot.genai, "Client", lambda: client)
    stores = client.file_search_stores
    stores.list.return_value = []
    with pytest.raises(ValueError, match="Run python main.py"):
        bot.create_session()
    stores.list.return_value = [Obj(display_name="support", name="existing")]
    meta = Obj(key="article_url", string_value=URLS["1"])
    stores.documents.list.return_value = [Obj(state="STATE_ACTIVE", display_name="1", custom_metadata=[meta])]
    _, name, _, urls = bot.create_session()
    assert name == "existing" and urls == {"1": URLS["1"]}
    stores.create.assert_not_called()


def test_refusal_uses_model_decision_not_phrases():
    supported = "If you can't find a file, check Trash."
    assert answer(supported).startswith(supported)
    assert answer(bot.NO_ANSWER) == bot.OUT_OF_SCOPE_REPLY
