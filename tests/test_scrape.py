import httpx
import pytest

from cowbot import cli
from cowbot.index import Page, Section, load_pages, save_page
from cowbot.scrape import EmptyPage, extract, scrape

SITE = "https://site.example"
TEXT = "Cattle graze for about eight hours a day and rest for longer. " * 5


def html(body, title="<i>Bos</i> taurus"):
    """A page laid out like a Wikipedia article."""
    return f"""<html><head><title>x</title><style>p {{}}</style></head><body>
        <a href="#main">Jump to content</a><nav>Menu</nav>
        <main><header><h1>{title}</h1></header>
        <div class="mw-indicators"><div class="mw-parser-output">Protected</div></div>
        <div id="mw-content-text"><div class="mw-parser-output">
        <div class="hatnote">For other uses, see X.</div>
        <table class="infobox"><tr><td>Box</td></tr></table>
        {body}<div class="navbox">Links</div><script>track()</script></div></div></main>
        <footer>Privacy</footer></body></html>"""


GOOD = html(f"<p>{TEXT}</p>")


class Site:
    """A pretend website. `pages` maps a path to HTML, a status code, or a response."""

    def __init__(self, pages, robots=404):
        self.pages = {"/robots.txt": robots, **pages}
        self.requested = []

    def __call__(self, request):
        self.requested.append(str(request.url))
        reply = self.pages[request.url.path]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply)
        if isinstance(reply, str):
            return httpx.Response(200, html=reply)
        return reply

    def scrape(self, folder, *paths, waits=None):
        client = httpx.Client(transport=httpx.MockTransport(self))
        wait = (waits if waits is not None else []).append
        return scrape([SITE + path for path in paths], folder, client, wait=wait)


def heading(level, text):
    edit = '<span class="mw-editsection">[<a href="/e">edit</a>]</span>'
    return f'<div class="mw-heading"><h{level}>{text}</h{level}>{edit}</div>'


def test_only_article_text_is_kept():
    body = f"""<p>Intro<sup class="reference">[1]</sup>.</p>{heading(2, "Grazing")}<p>{TEXT}</p>
        <figure>Caption</figure><p>Second<br>line<sup class="noprint">[citation needed]</sup></p>
        {heading(3, "Types")}<ul><li>One</li><li>Two <b>bold</b></li></ul>{heading(4, "Empty")}"""
    page = extract(html(body), SITE, "2026-01-01")
    assert (page.url, page.title, page.checked) == (SITE, "Bos taurus", "2026-01-01")
    assert page.sections == [
        Section("", "Intro."),
        Section("Grazing", f"{TEXT.strip()}\nSecond\nline"),
        Section("Types", "One\nTwo bold"),
    ]


def test_reference_sections_are_left_out():
    body = f"""<p>{TEXT}</p>{heading(2, "References")}<p>Smith 2001</p>{heading(3, "Books")}
        <p>Jones 1999</p>{heading(2, "Breeds")}<p>Jersey</p>{heading(2, "See also")}<p>A</p>"""
    page = extract(html(body), SITE, "2026-01-01")
    assert page.sections == [Section("", TEXT.strip()), Section("Breeds", "Jersey")]


def test_table_rows_stay_on_one_line():
    table = "<table><tr><th>Breed</th><th>Use</th></tr><tr><td>Angus</td><td>Beef</td></tr></table>"
    page = extract(html(f"<p>{TEXT}</p>{table}"), SITE, "2026-01-01")
    assert page.sections[0].text.endswith("\nBreed | Use\nAngus | Beef")


@pytest.mark.parametrize("page", [html("<p>Loading...</p>"), "<p>" + TEXT + "</p>", ""])
def test_page_without_enough_text_is_empty(page):
    with pytest.raises(EmptyPage):
        extract(page, SITE, "2026-01-01")


def test_good_pages_are_saved_and_blank_ones_reported(tmp_path):
    site = Site({"/a": GOOD, "/b": html("")})
    assert site.scrape(tmp_path, "/a", "/b") == [(SITE + "/b", "no readable text")]
    assert [page.url for page in load_pages(tmp_path)] == [SITE + "/a"]


def test_robots_txt_is_followed(tmp_path):
    site = Site({"/a": GOOD, "/b/x": GOOD}, robots="User-agent: *\nDisallow: /b/")
    assert site.scrape(tmp_path, "/b/x", "/a") == [(SITE + "/b/x", "blocked by robots.txt")]
    assert site.requested == [SITE + "/robots.txt", SITE + "/a"]


def test_unreadable_robots_txt_blocks_the_site(tmp_path):
    site = Site({"/a": GOOD, "/b": GOOD}, robots=403)
    reason = "couldn't read robots.txt (HTTP 403)"
    assert site.scrape(tmp_path, "/a", "/b") == [(SITE + "/a", reason), (SITE + "/b", reason)]
    assert site.requested == [SITE + "/robots.txt"]


def test_waits_a_second_between_requests(tmp_path):
    waits = []
    site = Site({"/a": GOOD, "/b": GOOD, "/c": GOOD})
    site.scrape(tmp_path, "/a", "/b", "/c", waits=waits)
    assert len(site.requested) == 4 and waits == [1, 1, 1]


def test_redirects_are_followed_only_within_the_site(tmp_path):
    away = httpx.Response(302, headers={"Location": "https://login.example/x"})
    moved = httpx.Response(301, headers={"Location": "/a/"})
    site = Site({"/a": moved, "/a/": GOOD, "/b": away, "/c": html("")})
    assert site.scrape(tmp_path, "/a", "/b") == [(SITE + "/b", "redirected to login.example")]
    assert [page.url for page in load_pages(tmp_path)] == [SITE + "/a"]
    assert not any("login.example" in url for url in site.requested)


@pytest.mark.parametrize(
    "reply,reason",
    [
        (403, "the site refused automated access (HTTP 403)"),
        (404, "HTTP 404"),
        (httpx.ReadTimeout("t"), "no reply"),
        (
            httpx.Response(200, content=b"%PDF", headers={"Content-Type": "application/pdf"}),
            "not a web page",
        ),
        (httpx.Response(302, headers={"Location": "/a"}), "too many redirects"),
    ],
)
def test_failures_are_explained(tmp_path, reply, reason):
    assert Site({"/a": reply}).scrape(tmp_path, "/a") == [(SITE + "/a", reason)]


def test_unlisted_pages_are_removed_but_failed_ones_kept(tmp_path):
    for path in ("/old", "/a"):
        save_page(Page(SITE + path, "Old", "2025-01-01", [Section("", "x")]), tmp_path)
    Site({"/a": 500}).scrape(tmp_path, "/a")
    assert [page.url for page in load_pages(tmp_path)] == [SITE + "/a"]


def test_command_reports_failures_and_keeps_good_pages(tmp_path, monkeypatch, capsys):
    site = Site({"/a": GOOD, "/b": 404})
    urls = tmp_path / "urls.txt"
    urls.write_text(f"{SITE}/a\n\n{SITE}/b\n")
    monkeypatch.setattr(cli, "URLS", urls)
    monkeypatch.setattr(cli, "SCRAPED", tmp_path / "out")
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    transport = httpx.MockTransport(site)
    monkeypatch.setattr(cli, "scrape_client", lambda: httpx.Client(transport=transport))
    assert cli.main(["scrape"]) == 1
    printed = capsys.readouterr()
    assert "Saved 1 of 2 pages." in printed.out
    assert f"{SITE}/b: HTTP 404" in printed.err
    assert len(load_pages(tmp_path / "out")) == 1


def test_same_path_on_two_sites_gets_two_files(tmp_path):
    for url in (SITE + "/a", "https://other.example/a", SITE + "/a?id=2"):
        save_page(Page(url, "A", "2026-01-01", []), tmp_path)
    assert len(load_pages(tmp_path)) == 3


def test_blank_heading_does_not_split_a_section():
    page = extract(html(f"<h3>Milk</h3><p>{TEXT}</p><h3> </h3><p>Cream</p>"), SITE, "2026-01-01")
    assert page.sections == [Section("Milk", f"{TEXT.strip()}\nCream")]
