"""HTTP API (FastAPI) and the chat page."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .ai import AIServiceError
from .config import settings
from .crawler import crawl, normalize_url
from .extract import ExtractionError, text_from_file
from .service import DocsBot

app = FastAPI(
    title="DocsBot",
    description="An AI assistant that answers questions from your website and documents.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("docsbot")


@app.exception_handler(AIServiceError)
async def ai_service_error(request: Request, exc: AIServiceError):
    """Quota, key or outage problems: tell the user what happened instead of a bare 500."""
    log.warning("AI service error on %s: %s", request.url.path, exc.__cause__ or exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on the server. The details are in the logs."},
    )


@lru_cache
def get_bot() -> DocsBot:
    """Build the real bot once. Tests replace this with a fake via dependency overrides."""
    from .ai import GeminiChat, GeminiEmbedder
    from .store import PgVectorStore

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add it.")
    return DocsBot(
        store=PgVectorStore(settings.database_url, settings.embedding_dim),
        embedder=GeminiEmbedder(
            settings.gemini_api_key,
            settings.embedding_model,
            settings.embedding_dim,
            per_minute=settings.embed_per_minute,
        ),
        chat=GeminiChat(settings.gemini_api_key, settings.chat_model),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
    )


Bot = Annotated[DocsBot, Depends(get_bot)]


# ------------------------------------------------------------ schemas


class WebsiteIn(BaseModel):
    url: str = Field(min_length=4, examples=["https://example.com"])
    max_pages: int = Field(default=settings.max_pages, ge=1, le=100)


class SourceOut(BaseModel):
    id: int
    kind: str
    name: str
    chunks: int


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class SourceRef(BaseModel):
    title: str
    url: str | None
    similarity: float


class AnswerOut(BaseModel):
    answer: str
    sources: list[SourceRef]


# ------------------------------------------------------------ routes


@app.get("/", include_in_schema=False)
def chat_page():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sources/website", response_model=SourceOut, status_code=201)
def add_website(body: WebsiteIn, bot: Bot):
    url = normalize_url(body.url)
    pages = crawl(url, max_pages=body.max_pages)
    if not pages:
        raise HTTPException(422, "No readable pages found. Check the URL or robots.txt.")
    source = bot.ingest_pages("website", url, pages)
    return SourceOut(id=source.id, kind=source.kind, name=source.name, chunks=source.chunks)


@app.post("/sources/file", response_model=SourceOut, status_code=201)
async def add_file(file: Annotated[UploadFile, File()], bot: Bot):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
    try:
        text = text_from_file(file.filename or "", data)
        source = bot.ingest_text("file", file.filename or "upload", text)
    except (ExtractionError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return SourceOut(id=source.id, kind=source.kind, name=source.name, chunks=source.chunks)


@app.get("/sources", response_model=list[SourceOut])
def list_sources(bot: Bot):
    return [
        SourceOut(id=s.id, kind=s.kind, name=s.name, chunks=s.chunks)
        for s in bot.store.list_sources()
    ]


@app.delete("/sources/{source_id}", status_code=204)
def delete_source(source_id: int, bot: Bot):
    if not bot.store.delete_source(source_id):
        raise HTTPException(404, "Source not found.")


@app.post("/ask", response_model=AnswerOut)
def ask(body: QuestionIn, bot: Bot):
    try:
        result = bot.ask(body.question)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return AnswerOut(
        answer=result.text,
        sources=[
            SourceRef(title=h.title, url=h.url, similarity=round(h.similarity, 3))
            for h in result.sources
        ],
    )
