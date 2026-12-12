"""Turn uploaded files and HTML pages into plain text."""

import io

from bs4 import BeautifulSoup
from pypdf import PdfReader

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}

# Page parts that are navigation or decoration, not content.
_NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "form", "svg", "iframe"]


class ExtractionError(Exception):
    """The file could not be read (wrong type, encrypted, empty...)."""


def text_from_file(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return text_from_pdf(data)
    if name.endswith((".txt", ".md")):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ExtractionError("The file is not valid UTF-8 text.") from exc
    raise ExtractionError("Only PDF, TXT and MD files are supported.")


def text_from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # pypdf raises several error types
        raise ExtractionError("The PDF could not be opened.") from exc
    if reader.is_encrypted:
        raise ExtractionError("The PDF is password-protected.")
    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text:
        raise ExtractionError("No text found. The PDF may be a scan (images only).")
    return text


def text_from_html(html: str) -> tuple[str, str]:
    """Return (title, main text) of an HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = [line.strip() for line in root.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    return title, text
