import pytest

from app.chunking import chunk_text, clean_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.") == ["Hello world."]


def test_chunks_respect_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(30))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_no_content_is_lost():
    sentences = [f"Fact number {i} is important." for i in range(100)]
    chunks = chunk_text(" ".join(sentences), size=200, overlap=40)
    joined = " ".join(chunks)
    for sentence in sentences:
        assert sentence in joined


def test_overlap_repeats_end_of_previous_chunk():
    text = "\n\n".join(f"Sentence about topic {i} here." for i in range(40))
    chunks = chunk_text(text, size=120, overlap=40)
    # Some words from the end of chunk 0 also start chunk 1.
    last_words = chunks[0].split()[-2:]
    assert all(word in chunks[1] for word in last_words)


def test_very_long_word_run_is_hard_split():
    chunks = chunk_text("x" * 2000, size=500, overlap=100)
    assert all(len(c) <= 500 for c in chunks)
    assert len(chunks) >= 4


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b c\n\n\n\nd") == "a b c\n\nd"


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size=size, overlap=overlap)
