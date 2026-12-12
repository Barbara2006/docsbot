"""The two AI parts: an embedder (text -> vector) and a chat model (prompt -> answer).

Both are small interfaces (Protocols). The app uses Gemini in production, and
the tests use fake versions, so tests run offline, fast and for free.
"""

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]: ...


class ChatModel(Protocol):
    def answer(self, prompt: str) -> str: ...


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str, dim: int):
        from google import genai  # imported here so tests don't need the SDK configured

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dim = dim

    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            output_dimensionality=self._dim,
            task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
        )
        vectors: list[list[float]] = []
        # Send in small batches to stay within request limits.
        for i in range(0, len(texts), 50):
            result = self._client.models.embed_content(
                model=self._model, contents=texts[i : i + 50], config=config
            )
            vectors.extend(normalize(e.values) for e in result.embeddings)
        return vectors


class GeminiChat:
    def __init__(self, api_key: str, model: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def answer(self, prompt: str) -> str:
        response = self._client.models.generate_content(model=self._model, contents=prompt)
        return (response.text or "").strip()


def normalize(vector: list[float]) -> list[float]:
    """Scale to length 1, so cosine similarity is just a dot product.
    Reduced-size Gemini embeddings are not pre-normalized."""
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeEmbedder:
    """Bag-of-words hashing embedder for tests. Texts sharing words get similar vectors."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for word in text.lower().split():
                word = word.strip(".,!?:;()\"'")
                if word:
                    bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                    vector[bucket] += 1.0
            vectors.append(normalize(vector))
        return vectors


class FakeChat:
    """Records every prompt and returns a fixed answer."""

    def __init__(self, reply: str = "Fake answer."):
        self.reply = reply
        self.prompts: list[str] = []

    def answer(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply
