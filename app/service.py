"""The core logic: ingest text, and answer questions from it (RAG).

RAG = Retrieval-Augmented Generation:
1. Retrieve: turn the question into a vector and find the most similar chunks.
2. Augment: put those chunks into the prompt as the only allowed information.
3. Generate: let the language model write the answer, citing the sources.
"""

from dataclasses import dataclass

from .ai import ChatModel, Embedder
from .chunking import chunk_text
from .crawler import Page
from .store import ChunkIn, Hit, Source, Store

NO_ANSWER = "I couldn't find that in the provided content."

PROMPT_TEMPLATE = """You are a helpful assistant.
Answer questions using ONLY the context below.

Rules:
- If the answer is not in the context, reply exactly: "{no_answer}"
- Do not use outside knowledge and do not guess.
- Always answer in the same language as the question, even if the context is in another language.
- Be concise. Mention which source [n] you used.

Context:
{context}

Question: {question}
Answer:"""


@dataclass
class Answer:
    text: str
    sources: list[Hit]


class DocsBot:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        chat: ChatModel,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        top_k: int = 5,
        min_similarity: float = 0.55,
    ):
        self.store = store
        self.embedder = embedder
        self.chat = chat
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.min_similarity = min_similarity

    # ------------------------------------------------------------ ingest

    def ingest_pages(self, kind: str, name: str, pages: list[Page]) -> Source:
        texts, meta = [], []
        for page in pages:
            for chunk in chunk_text(page.text, self.chunk_size, self.chunk_overlap):
                texts.append(chunk)
                meta.append((page.title, page.url))
        if not texts:
            raise ValueError("No readable text was found.")

        vectors = self.embedder.embed(texts)
        chunks = [
            ChunkIn(text=t, title=title, url=url, embedding=v)
            for t, (title, url), v in zip(texts, meta, vectors, strict=True)
        ]
        return self.store.add_source(kind, name, chunks)

    def ingest_text(self, kind: str, name: str, text: str) -> Source:
        return self.ingest_pages(kind, name, [Page(url=None, title=name, text=text)])

    # ------------------------------------------------------------ answer

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")

        [query_vector] = self.embedder.embed([question], is_query=True)
        hits = [
            h
            for h in self.store.search(query_vector, self.top_k)
            if h.similarity >= self.min_similarity
        ]
        # Nothing relevant: answer honestly without calling the model (saves cost too).
        if not hits:
            return Answer(NO_ANSWER, [])

        prompt = build_prompt(question, hits)
        return Answer(self.chat.answer(prompt), hits)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        where = hit.url or hit.source_name
        blocks.append(f"[{i}] {hit.title} ({where})\n{hit.text}")
    return PROMPT_TEMPLATE.format(
        no_answer=NO_ANSWER, context="\n\n".join(blocks), question=question
    )
