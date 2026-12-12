# DocsBot

An AI assistant that answers questions about a business from its **own website and documents** and shows where each answer came from.

Give it a website URL or upload a PDF, then ask questions like *"What are your opening hours?"* or *"How much does delivery cost?"*. If the answer isn't in the content, it says so instead of making something up.

<!-- After you run it: take a screenshot of a real conversation, save it as docs/screenshot.png, then replace this line with:
![DocsBot chat page](docs/screenshot.png) -->

## Features

- **Website reading**: crawls a site politely (same domain only, respects `robots.txt`, page limit) and keeps the main text without menus and footers
- **File upload**: PDF, TXT and Markdown, with clear errors for scanned or password-protected PDFs
- **Answers with sources**: each answer lists the pages it used, with links
- **No guessing**: questions with no relevant content get an honest "I couldn't find that", without calling the AI model (which also saves cost)
- **Free-tier friendly**: paces embedding requests to stay under Gemini's per-minute quota, waits and retries when Google asks, and shows clear messages for quota, key or model problems
- **Answers in the question's language**: ask in Georgian, English or Russian
- **REST API** with interactive docs at `/docs`, plus a simple chat page at `/`

## How it works

DocsBot uses **RAG** (Retrieval-Augmented Generation):

```mermaid
flowchart LR
    A[Website / PDF] --> B[Extract text]
    B --> C[Split into chunks]
    C --> D[Gemini embeddings]
    D --> E[(PostgreSQL + pgvector)]
    Q[Question] --> F[Embed question]
    F --> G[Find most similar chunks]
    E --> G
    G --> H{Similar enough?}
    H -- no --> I["I couldn't find that"]
    H -- yes --> J[Gemini writes the answer<br/>from those chunks only]
    J --> K[Answer + sources]
```

1. **Ingest**: text is split into ~1,200-character chunks with overlap, on paragraph and sentence boundaries. Each chunk becomes a vector (a list of numbers that captures its meaning).
2. **Retrieve**: the question becomes a vector too, and pgvector finds the closest chunks by cosine similarity, using an HNSW index.
3. **Generate**: the best chunks go into a prompt that tells the model to answer **only** from them and cite them.

## Design decisions

| Decision | Why |
|---|---|
| PostgreSQL + pgvector instead of a separate vector database | One database for data and vectors: transactions, joins and backups for free |
| A similarity threshold before calling the model | Prevents confident answers from unrelated text, and skips the API call when nothing matches |
| `Embedder`, `ChatModel` and `Store` are small interfaces | Tests use fake versions, so they run offline, free and in under a second |
| Source and chunks saved in one transaction | A failed upload never leaves half a document behind |
| Deleting a source cascades to its chunks | Removing content really removes it from answers |
| A sliding-window rate limiter in front of the embedding API | The free tier counts every chunk as a request; pacing beats failing halfway through a website |
| AI errors mapped to clear HTTP 503 messages | The user learns "limit reached, wait a minute" instead of a bare 500 |

## Tech stack

Python 3.12 · FastAPI · PostgreSQL 16 + pgvector · Google Gemini (`google-genai`) · httpx · BeautifulSoup · pypdf · pytest · Ruff · Docker · GitHub Actions

## Run it

You need a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

**With Docker (easiest)**

```bash
cp .env.example .env        # then put your GEMINI_API_KEY in .env
docker compose up --build
```

Open http://localhost:8000 for the chat page, or http://localhost:8000/docs for the API.

**Without Docker**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
docker compose up -d db            # or use any PostgreSQL 16 with pgvector
cp .env.example .env               # add your key
uvicorn app.main:app --reload
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/sources/website` | Read a website: `{"url": "https://example.com", "max_pages": 20}` |
| `POST` | `/sources/file` | Upload a PDF, TXT or MD file (form field `file`) |
| `GET` | `/sources` | List sources with their chunk counts |
| `DELETE` | `/sources/{id}` | Remove a source and everything learned from it |
| `POST` | `/ask` | Ask a question: `{"question": "..."}` → answer and sources |

## Tests

```bash
pytest                                   # 42 tests, no network or API key needed
TEST_DATABASE_URL=postgresql://docsbot:docsbot@localhost:5432/docsbot pytest   # + real database tests
```

The crawler is tested against a fake website (`httpx.MockTransport`), including `robots.txt`, other domains, files and broken connections. CI runs lint and all tests, including the database tests, on every push.

## Project structure

```
app/
  main.py       HTTP API and chat page
  service.py    ingest + answer (the RAG logic)
  crawler.py    website crawler
  extract.py    text from HTML, PDF, TXT
  chunking.py   splitting text into chunks
  ai.py         Gemini embedder and chat model (+ fakes for tests)
  store.py      PostgreSQL/pgvector store (+ in-memory store for tests)
  static/       chat page
tests/
```

## Next steps

- Background ingestion with progress updates, so large sites don't block the request
- OCR for scanned PDFs
- Workspaces with logins, so each business only sees its own content
- An embeddable chat widget for any website
- Evaluation set: a list of questions with expected answers, to measure quality after each change
