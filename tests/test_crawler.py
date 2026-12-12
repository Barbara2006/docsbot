"""Crawler tests use httpx.MockTransport: a fake website served from a dict, no network."""

import httpx

from app.crawler import crawl, extract_links, normalize_url, same_site

SITE = {
    "/robots.txt": ("text/plain", "User-agent: *\nDisallow: /private\n"),
    "/": (
        "text/html",
        """<html><head><title>Home</title></head><body>
        <nav>Menu</nav><main><h1>Welcome to Cafe Tbilisi</h1><p>Best khachapuri in town.</p></main>
        <a href="/hours">Hours</a> <a href="/private/admin">Admin</a>
        <a href="https://other-site.com/x">Elsewhere</a> <a href="/menu.pdf">Menu PDF</a>
        <a href="mailto:hi@cafe.ge">Mail</a> <a href="/hours#top">Hours again</a></body></html>""",
    ),
    "/hours": (
        "text/html",
        """<html><head><title>Hours</title></head><body>
        <main><p>We are open 9:00 to 22:00 every day.</p></main>
        <a href="/">Home</a></body></html>""",
    ),
    "/private/admin": ("text/html", "<html><body><main>Secret</main></body></html>"),
}


def fake_site(request: httpx.Request) -> httpx.Response:
    if request.url.host != "cafe.ge" or request.url.path not in SITE:
        return httpx.Response(404)
    content_type, body = SITE[request.url.path]
    return httpx.Response(200, headers={"content-type": content_type}, text=body)


def client() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake_site))


def test_crawls_same_site_and_respects_robots():
    pages = crawl("cafe.ge", client=client())
    urls = {p.url for p in pages}
    assert urls == {"https://cafe.ge/", "https://cafe.ge/hours"}  # no /private, no other site


def test_page_text_skips_navigation():
    home = crawl("https://cafe.ge", client=client())[0]
    assert home.title == "Home"
    assert "khachapuri" in home.text
    assert "Menu" not in home.text


def test_max_pages_is_respected():
    assert len(crawl("https://cafe.ge", max_pages=1, client=client())) == 1


def test_unreachable_site_returns_nothing():
    def down(request):
        raise httpx.ConnectError("down")

    assert crawl("https://cafe.ge", client=httpx.Client(transport=httpx.MockTransport(down))) == []


def test_normalize_url():
    assert normalize_url("Cafe.GE/about/#team") == "https://cafe.ge/about"
    assert normalize_url("https://cafe.ge") == "https://cafe.ge/"


def test_same_site_ignores_www():
    assert same_site("https://www.cafe.ge/a", "https://cafe.ge/")
    assert not same_site("https://evil.com/", "https://cafe.ge/")


def test_extract_links_filters_files_and_mailto():
    links = extract_links(SITE["/"][1], "https://cafe.ge/")
    assert "https://cafe.ge/menu.pdf" not in links
    assert not any(link.startswith("mailto:") for link in links)
    assert "https://cafe.ge/hours" in links
