import pytest
from fastapi.testclient import TestClient

from app.ai import FakeChat, FakeEmbedder
from app.main import app, get_bot
from app.service import DocsBot
from app.store import MemoryStore


@pytest.fixture
def client():
    bot = DocsBot(
        MemoryStore(), FakeEmbedder(), FakeChat("Khachapuri costs 15 GEL."), min_similarity=0.1
    )
    app.dependency_overrides[get_bot] = lambda: bot
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "DocsBot" in response.text


def test_upload_then_ask(client):
    upload = client.post(
        "/sources/file",
        files={
            "file": (
                "menu.txt",
                b"Menu: khachapuri costs 15 GEL. Lobiani costs 8 GEL.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    assert upload.json()["chunks"] == 1

    answer = client.post("/ask", json={"question": "How much does khachapuri cost?"})
    assert answer.status_code == 200
    body = answer.json()
    assert body["answer"] == "Khachapuri costs 15 GEL."
    assert body["sources"][0]["title"] == "menu.txt"


def test_unsupported_file_type_rejected(client):
    response = client.post("/sources/file", files={"file": ("photo.png", b"\x89PNG", "image/png")})
    assert response.status_code == 422
    assert "supported" in response.json()["detail"]


def test_list_and_delete_sources(client):
    created = client.post(
        "/sources/file", files={"file": ("a.txt", b"Some text here.", "text/plain")}
    ).json()
    assert [s["id"] for s in client.get("/sources").json()] == [created["id"]]
    assert client.delete(f"/sources/{created['id']}").status_code == 204
    assert client.delete(f"/sources/{created['id']}").status_code == 404
    assert client.get("/sources").json() == []


def test_empty_question_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
