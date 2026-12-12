"""Where chunks and their vectors live.

`PgVectorStore` uses PostgreSQL with the pgvector extension (production).
`MemoryStore` keeps everything in a Python list (tests and quick demos).
Both have the same methods, so the rest of the app doesn't care which one it gets.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol


@dataclass
class Source:
    id: int
    kind: str  # "website" or "file"
    name: str
    chunks: int
    created_at: datetime


@dataclass
class Hit:
    text: str
    title: str
    url: str | None
    source_name: str
    similarity: float


@dataclass
class ChunkIn:
    text: str
    title: str
    url: str | None
    embedding: list[float]


class Store(Protocol):
    def add_source(self, kind: str, name: str, chunks: list[ChunkIn]) -> Source: ...
    def search(self, query_vector: list[float], k: int) -> list[Hit]: ...
    def list_sources(self) -> list[Source]: ...
    def delete_source(self, source_id: int) -> bool: ...


# ---------------------------------------------------------------- in memory


@dataclass
class _MemChunk:
    source_id: int
    chunk: ChunkIn


@dataclass
class MemoryStore:
    _sources: dict[int, Source] = field(default_factory=dict)
    _chunks: list[_MemChunk] = field(default_factory=list)
    _next_id: int = 1

    def add_source(self, kind: str, name: str, chunks: list[ChunkIn]) -> Source:
        source = Source(self._next_id, kind, name, len(chunks), datetime.now(UTC))
        self._sources[source.id] = source
        self._chunks.extend(_MemChunk(source.id, c) for c in chunks)
        self._next_id += 1
        return source

    def search(self, query_vector: list[float], k: int) -> list[Hit]:
        scored = []
        for item in self._chunks:
            similarity = sum(a * b for a, b in zip(query_vector, item.chunk.embedding, strict=True))
            source = self._sources[item.source_id]
            scored.append(
                Hit(item.chunk.text, item.chunk.title, item.chunk.url, source.name, similarity)
            )
        scored.sort(key=lambda h: h.similarity, reverse=True)
        return scored[:k]

    def list_sources(self) -> list[Source]:
        return sorted(self._sources.values(), key=lambda s: s.created_at, reverse=True)

    def delete_source(self, source_id: int) -> bool:
        if source_id not in self._sources:
            return False
        del self._sources[source_id]
        self._chunks = [c for c in self._chunks if c.source_id != source_id]
        return True


# ---------------------------------------------------------------- postgres


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS sources (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('website', 'file')),
    name        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    source_id   BIGINT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    title       TEXT NOT NULL,
    url         TEXT,
    content     TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL
);

-- HNSW index: fast approximate nearest-neighbour search by cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


class PgVectorStore:
    def __init__(self, database_url: str, dim: int):
        import psycopg
        from pgvector.psycopg import register_vector

        self._conn = psycopg.connect(database_url, autocommit=True)
        self._conn.execute(SCHEMA.format(dim=int(dim)))
        register_vector(self._conn)

    def add_source(self, kind: str, name: str, chunks: list[ChunkIn]) -> Source:
        import numpy as np

        # One transaction: either the source and all its chunks are saved, or nothing.
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sources (kind, name) VALUES (%s, %s) RETURNING id, created_at",
                (kind, name),
            )
            source_id, created_at = cur.fetchone()
            cur.executemany(
                "INSERT INTO chunks (source_id, title, url, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s)",
                [(source_id, c.title, c.url, c.text, np.array(c.embedding)) for c in chunks],
            )
        return Source(source_id, kind, name, len(chunks), created_at)

    def search(self, query_vector: list[float], k: int) -> list[Hit]:
        import numpy as np

        rows = self._conn.execute(
            """
            SELECT c.content, c.title, c.url, s.name,
                   1 - (c.embedding <=> %(q)s) AS similarity
            FROM chunks c JOIN sources s ON s.id = c.source_id
            ORDER BY c.embedding <=> %(q)s
            LIMIT %(k)s
            """,
            {"q": np.array(query_vector), "k": k},
        ).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], float(r[4])) for r in rows]

    def list_sources(self) -> list[Source]:
        rows = self._conn.execute(
            """
            SELECT s.id, s.kind, s.name, count(c.id), s.created_at
            FROM sources s LEFT JOIN chunks c ON c.source_id = s.id
            GROUP BY s.id ORDER BY s.created_at DESC
            """
        ).fetchall()
        return [Source(*row) for row in rows]

    def delete_source(self, source_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))
        return cur.rowcount > 0
