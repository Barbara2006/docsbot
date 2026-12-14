"""The two AI parts: an embedder (text -> vector) and a chat model (prompt -> answer).

Both are small interfaces (Protocols). The app uses Gemini in production, and
the tests use fake versions, so tests run offline, fast and for free.
"""

import hashlib
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]: ...


class ChatModel(Protocol):
    def answer(self, prompt: str) -> str: ...


class AIServiceError(Exception):
    """The AI provider failed in a way the user should hear about (quota, bad key, outage)."""


# ---------------------------------------------------------------- rate limiting


class RateLimiter:
    """Allows at most `limit` units per `window` seconds (a sliding window).

    Gemini's free tier counts every text in an embedding batch as one request,
    so the embedder asks for one unit per text before sending a batch.
    """

    def __init__(
        self,
        limit: int,
        window: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window = window
        self._clock = clock
        self._sleep = sleep
        self._used: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, units: int = 1) -> None:
        if units > self.limit:
            raise ValueError("cannot acquire more units than the limit at once")
        with self._lock:
            while True:
                now = self._clock()
                while self._used and now - self._used[0] >= self.window:
                    self._used.popleft()
                if len(self._used) + units <= self.limit:
                    self._used.extend([now] * units)
                    return
                # Wait until enough old units leave the window.
                oldest_needed = self._used[len(self._used) + units - self.limit - 1]
                self._sleep(max(oldest_needed + self.window - now, 0.05))


# ---------------------------------------------------------------- Gemini


_RETRY_IN = re.compile(r"retry in ([\d.]+)s", re.IGNORECASE)


def retry_delay(error: Exception, default: float = 30.0) -> float:
    """Read 'Please retry in 52.1s' from a Gemini quota error."""
    match = _RETRY_IN.search(str(error))
    return min(float(match.group(1)) + 0.5, 65.0) if match else default


def _call_gemini(
    call: Callable[[], object], retries: int = 3, sleep: Callable[[float], None] = time.sleep
):
    """Run a Gemini call. On 'quota exceeded' (429), wait as long as Google asks and retry.
    Any other failure becomes an AIServiceError with a message a person can act on."""
    from google.genai import errors

    for attempt in range(retries + 1):
        try:
            return call()
        except errors.APIError as exc:
            if exc.code in (429, 500, 503) and attempt < retries:
                # 429 = too many requests: wait as long as Google asks.
                # 500/503 = Google overloaded: wait 1, 2, 4... seconds.
                sleep(retry_delay(exc) if exc.code == 429 else 2**attempt)
                continue
            if exc.code == 429:
                raise AIServiceError(
                    "The AI service's free-tier limit was reached. Wait a minute and try again."
                ) from exc
            if exc.code in (400, 401, 403):
                raise AIServiceError(
                    "The AI service rejected the request. Check GEMINI_API_KEY and the model "
                    f"names in .env. ({exc.code} {exc.status})"
                ) from exc
            if exc.code == 404:
                raise AIServiceError(
                    f"Model not found. Check CHAT_MODEL / EMBEDDING_MODEL in .env. ({exc.status})"
                ) from exc
            raise AIServiceError(f"The AI service failed ({exc.code}). Try again shortly.") from exc
        except Exception as exc:  # network errors, timeouts
            raise AIServiceError("Could not reach the AI service. Check your connection.") from exc


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        dim: int,
        per_minute: int = 90,
        batch_size: int = 20,
        client=None,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if client is None:
            from google import genai  # imported here so tests don't need the SDK configured

            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model
        self._dim = dim
        self._batch_size = min(batch_size, per_minute)
        self._limiter = limiter or RateLimiter(per_minute)
        self._sleep = sleep

    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            output_dimensionality=self._dim,
            task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
        )
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            self._limiter.acquire(len(batch))  # stay under the per-minute quota
            result = _call_gemini(
                lambda batch=batch: self._client.models.embed_content(
                    model=self._model, contents=batch, config=config
                ),
                sleep=self._sleep,
            )
            vectors.extend(normalize(e.values) for e in result.embeddings)
        return vectors


class GeminiChat:
    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model

    def answer(self, prompt: str) -> str:
        response = _call_gemini(
            lambda: self._client.models.generate_content(model=self._model, contents=prompt),
            retries=2,
        )
        return (response.text or "").strip()


def normalize(vector: list[float]) -> list[float]:
    """Scale to length 1, so cosine similarity is just a dot product.
    Reduced-size Gemini embeddings are not pre-normalized."""
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


# ---------------------------------------------------------------- fakes for tests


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
