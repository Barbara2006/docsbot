"""A small, polite website crawler.

Rules:
- stays on the same domain as the start URL
- respects robots.txt
- stops after `max_pages` pages
- reads only HTML pages
"""

from collections import deque
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from .extract import text_from_html

USER_AGENT = "DocsBot/1.0 (+https://github.com/Barbara2006)"
_SKIP_EXTENSIONS = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".zip",
    ".mp4",
    ".mp3",
    ".css",
    ".js",
    ".xml",
    ".ico",
    ".doc",
    ".docx",
    ".xlsx",
)


@dataclass
class Page:
    url: str | None  # None for uploaded files
    title: str
    text: str


def normalize_url(url: str) -> str:
    """Add https:// if missing, drop #fragments and trailing slashes."""
    url = url.strip()
    if not urlparse(url).scheme:
        url = "https://" + url
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    return parsed._replace(path=path, netloc=parsed.netloc.lower()).geturl()


def same_site(url: str, start: str) -> bool:
    host = urlparse(url).netloc.lower().removeprefix("www.")
    return host == urlparse(start).netloc.lower().removeprefix("www.")


def extract_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:")):
            continue
        absolute = normalize_url(urljoin(base_url, href))
        if urlparse(absolute).scheme not in ("http", "https"):
            continue
        if urlparse(absolute).path.lower().endswith(_SKIP_EXTENSIONS):
            continue
        links.append(absolute)
    return links


def _load_robots(client: httpx.Client, start: str) -> RobotFileParser:
    parsed = urlparse(start)
    robots = RobotFileParser()
    try:
        response = client.get(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
        robots.parse(response.text.splitlines() if response.status_code == 200 else [])
    except httpx.HTTPError:
        robots.parse([])  # no robots.txt reachable: allow
    return robots


def crawl(start_url: str, max_pages: int = 20, client: httpx.Client | None = None) -> list[Page]:
    start = normalize_url(start_url)
    owns_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True
    )
    try:
        robots = _load_robots(client, start)
        queue: deque[str] = deque([start])
        seen = {start}
        pages: list[Page] = []

        while queue and len(pages) < max_pages:
            url = queue.popleft()
            if not robots.can_fetch(USER_AGENT, url):
                continue
            try:
                response = client.get(url)
            except httpx.HTTPError:
                continue
            content_type = response.headers.get("content-type", "")
            if response.status_code != 200 or "text/html" not in content_type:
                continue

            title, text = text_from_html(response.text)
            if text:
                pages.append(Page(url=url, title=title or url, text=text))

            for link in extract_links(response.text, url):
                if link not in seen and same_site(link, start):
                    seen.add(link)
                    queue.append(link)
        return pages
    finally:
        if owns_client:
            client.close()
