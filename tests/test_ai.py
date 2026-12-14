"""Tests for rate limiting and Gemini error handling, using a fake clock and a fake client."""

from types import SimpleNamespace

import pytest
from google.genai import errors

from app.ai import AIServiceError, GeminiChat, GeminiEmbedder, RateLimiter, retry_delay


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def quota_error(seconds: float = 3.5) -> errors.ClientError:
    message = f"Quota exceeded. Please retry in {seconds}s."
    return errors.ClientError(
        429, {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}}, None
    )


class FakeModels:
    """Stands in for client.models. Raises the queued errors first, then succeeds."""

    def __init__(self, failures=()):
        self.failures = list(failures)
        self.batches: list[list[str]] = []

    def embed_content(self, model, contents, config):
        if self.failures:
            raise self.failures.pop(0)
        self.batches.append(list(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])

    def generate_content(self, model, contents):
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(text=" An answer. ")


def embedder(models: FakeModels, clock: FakeClock, per_minute=10, batch_size=4):
    return GeminiEmbedder(
        "key",
        "model",
        2,
        per_minute=per_minute,
        batch_size=batch_size,
        client=SimpleNamespace(models=models),
        limiter=RateLimiter(per_minute, clock=clock, sleep=clock.sleep),
        sleep=clock.sleep,
    )


# ---------------------------------------------------------------- rate limiter


def test_limiter_allows_up_to_limit_without_waiting():
    clock = FakeClock()
    limiter = RateLimiter(5, clock=clock, sleep=clock.sleep)
    limiter.acquire(3)
    limiter.acquire(2)
    assert clock.sleeps == []


def test_limiter_waits_for_the_window_to_free_up():
    clock = FakeClock()
    limiter = RateLimiter(5, window=60, clock=clock, sleep=clock.sleep)
    limiter.acquire(5)
    clock.now = 10
    limiter.acquire(1)
    assert clock.now == pytest.approx(60)  # waited until the first units expired


def test_limiter_rejects_impossible_requests():
    with pytest.raises(ValueError):
        RateLimiter(5).acquire(6)


# ---------------------------------------------------------------- Gemini calls


def test_retry_delay_reads_googles_hint():
    assert retry_delay(quota_error(52.1)) == pytest.approx(52.6)
    assert retry_delay(Exception("no hint")) == 30.0


def test_embedder_batches_normalizes_and_respects_quota():
    clock = FakeClock()
    models = FakeModels()
    vectors = embedder(models, clock, per_minute=10, batch_size=4).embed(
        [f"t{i}" for i in range(12)]
    )

    assert [len(b) for b in models.batches] == [4, 4, 4]
    assert vectors[0] == pytest.approx([0.6, 0.8])  # [3, 4] scaled to length 1
    assert clock.now >= 60  # 12 texts > 10 per minute, so it had to wait


def test_embedder_retries_after_quota_error():
    clock = FakeClock()
    models = FakeModels(failures=[quota_error(2)])
    assert len(embedder(models, clock).embed(["hello"])) == 1
    assert clock.sleeps == [pytest.approx(2.5)]


def test_embedder_gives_up_with_clear_message():
    models = FakeModels(failures=[quota_error(1)] * 10)
    with pytest.raises(AIServiceError, match="free-tier limit"):
        embedder(models, FakeClock()).embed(["hello"])


def test_bad_key_becomes_clear_error():
    bad_key = errors.ClientError(
        400,
        {"error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT"}},
        None,
    )
    with pytest.raises(AIServiceError, match="GEMINI_API_KEY"):
        embedder(FakeModels(failures=[bad_key]), FakeClock()).embed(["hello"])


def test_network_failure_becomes_clear_error():
    with pytest.raises(AIServiceError, match="reach"):
        embedder(FakeModels(failures=[ConnectionError("down")]), FakeClock()).embed(["hello"])


def test_chat_strips_answer():
    chat = GeminiChat("key", "model", client=SimpleNamespace(models=FakeModels()))
    assert chat.answer("prompt") == "An answer."


def test_chat_retries_when_google_is_overloaded():
    overloaded = errors.ServerError(
        503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}, None
    )
    chat = GeminiChat("key", "model", client=SimpleNamespace(models=FakeModels([overloaded])))
    assert chat.answer("prompt") == "An answer."
