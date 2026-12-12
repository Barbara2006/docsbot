"""Runs against a real PostgreSQL + pgvector database.

Skipped unless TEST_DATABASE_URL is set, e.g.
    TEST_DATABASE_URL=postgresql://docsbot:docsbot@localhost:5432/docsbot pytest
"""

import os
import uuid

import pytest

from app.ai import FakeChat, FakeEmbedder
from app.service import NO_ANSWER, DocsBot

DB_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def bot():
    from app.store import PgVectorStore

    store = PgVectorStore(DB_URL, dim=64)
    yield DocsBot(store, FakeEmbedder(64), FakeChat("We open at 9:00."), min_similarity=0.3)


def test_round_trip(bot):
    name = f"faq-{uuid.uuid4().hex[:6]}.txt"
    source = bot.ingest_text("file", name, "Opening hours: we open at 9:00 every day.")
    try:
        assert name in [s.name for s in bot.store.list_sources()]
        answer = bot.ask("When do you open? opening hours")
        assert answer.text == "We open at 9:00."
        assert answer.sources[0].source_name == name
    finally:
        assert bot.store.delete_source(source.id)
    assert name not in [s.name for s in bot.store.list_sources()]


def test_unrelated_question(bot):
    source = bot.ingest_text("file", "faq.txt", "Opening hours: we open at 9:00 every day.")
    try:
        assert bot.ask("quantum lattice gauge").text == NO_ANSWER
    finally:
        bot.store.delete_source(source.id)
