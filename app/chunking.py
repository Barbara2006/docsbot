"""Split long text into overlapping chunks that fit an embedding model.

Chunks break on paragraph and sentence boundaries where possible, so a chunk
rarely starts or ends in the middle of a sentence. The overlap keeps context
that spans a boundary findable from either side.
"""

import re


def clean_text(text: str) -> str:
    """Collapse runs of spaces and blank lines left over from HTML or PDFs."""
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _split_sentences(paragraph: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", paragraph)
    return [p for p in parts if p.strip()]


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size")

    text = clean_text(text)
    if not text:
        return []

    # Build a list of pieces no longer than `size`: paragraphs, else sentences,
    # else hard slices for very long sentences.
    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        if len(paragraph) <= size:
            pieces.append(paragraph)
            continue
        for sentence in _split_sentences(paragraph):
            if len(sentence) <= size:
                pieces.append(sentence)
            else:
                step = size - overlap
                pieces.extend(sentence[i : i + size] for i in range(0, len(sentence), step))

    # Greedily pack pieces into chunks, carrying an overlap tail forward.
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # Start the tail at a word boundary so it doesn't begin mid-word.
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {piece}".strip() if tail else piece
            if len(current) > size:
                current = piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks
