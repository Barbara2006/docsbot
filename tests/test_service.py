import pytest

from app.ai import FakeChat, FakeEmbedder
from app.crawler import Page
from app.service import NO_ANSWER, DocsBot, build_prompt
from app.store import MemoryStore


@pytest.fixture
def bot():
    return DocsBot(MemoryStore(), FakeEmbedder(), FakeChat("We open at 9:00."), min_similarity=0.3)


def test_ingest_creates_source_with_chunks(bot):
    source = bot.ingest_text("file", "faq.txt", "Opening hours: we open at 9:00 every day.")
    assert source.kind == "file"
    assert source.chunks == 1
    assert bot.store.list_sources()[0].name == "faq.txt"


def test_ingest_empty_text_is_rejected(bot):
    with pytest.raises(ValueError):
        bot.ingest_text("file", "empty.txt", "   ")


def test_relevant_question_uses_context(bot):
    bot.ingest_pages(
        "website",
        "https://cafe.ge/",
        [
            Page("https://cafe.ge/hours", "Hours", "Opening hours: we open at 9:00 every day."),
            Page("https://cafe.ge/menu", "Menu", "Khachapuri costs 15 GEL."),
        ],
    )
    answer = bot.ask("When do you open? What are the opening hours?")

    assert answer.text == "We open at 9:00."
    assert answer.sources[0].url == "https://cafe.ge/hours"
    prompt = bot.chat.prompts[-1]
    assert "we open at 9:00" in prompt
    assert "When do you open?" in prompt


def test_unrelated_question_returns_no_answer_without_calling_model(bot):
    bot.ingest_text("file", "faq.txt", "Opening hours: we open at 9:00 every day.")
    answer = bot.ask("quantum chromodynamics lattice gauge")
    assert answer.text == NO_ANSWER
    assert answer.sources == []
    assert bot.chat.prompts == []  # no API cost for questions we can't answer


def test_empty_question_rejected(bot):
    with pytest.raises(ValueError):
        bot.ask("   ")


def test_deleting_source_removes_its_chunks(bot):
    source = bot.ingest_text("file", "faq.txt", "Opening hours: we open at 9:00.")
    assert bot.store.delete_source(source.id)
    assert bot.ask("opening hours").text == NO_ANSWER


def test_prompt_numbers_sources_and_forbids_guessing():
    from app.store import Hit

    prompt = build_prompt(
        "Price?", [Hit("Khachapuri costs 15 GEL.", "Menu", "https://cafe.ge/menu", "cafe", 0.9)]
    )
    assert "[1] Menu (https://cafe.ge/menu)" in prompt
    assert "ONLY the context" in prompt
    assert NO_ANSWER in prompt
