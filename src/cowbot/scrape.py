"""Downloads pages politely and keeps only their readable text.

One request a second. Follows robots.txt, and never leaves the site a URL points to.
"""

import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup, Tag

from cowbot.index import Page, Section, load_pages, page_path, save_page

USER_AGENT = "cowbot-scraper/1.0"
SECONDS_BETWEEN_REQUESTS = 1
MAX_REDIRECTS = 5
MIN_TEXT = 200

# Wikipedia's article text comes first, then the usual places on other sites.
CONTENT = ("#mw-content-text .mw-parser-output", "main", "article")
NOT_CONTENT = (
    "nav, header, footer, aside, form, script, style, noscript, h1, figure, "
    ".mw-editsection, .reference, .noprint, .hatnote, .infobox, .navbox, .sidebar, .metadata, "
    ".shortdescription, .gallery, .toc"
)
SKIPPED_SECTIONS = {
    "bibliography",
    "citations",
    "explanatory notes",
    "external links",
    "footnotes",
    "further reading",
    "general and cited references",
    "notes",
    "notes and references",
    "references",
    "see also",
    "sources",
    "works cited",
}
BLOCKS = "address, blockquote, br, dd, div, dt, h5, h6, li, ol, p, pre, table, tr, ul"
HEADING_MARK = "\0"


class EmptyPage(Exception):
    """The page has too little text to be useful."""


class PageError(Exception):
    """The page could not be downloaded. The message says why."""


def _text(tag: Tag) -> str:
    return " ".join(tag.get_text(" ").split())


def extract(html: str, url: str, checked: str) -> Page:
    """Split a page into sections at each heading. Table rows become `cell | cell` lines.

    Reference lists and other SKIPPED_SECTIONS are dropped, along with their subsections.
    """
    soup = BeautifulSoup(html, "html.parser")
    content = next((tag for css in CONTENT if (tag := soup.select_one(css))), None)
    if content is None:
        raise EmptyPage(url)
    name = content.find("h1") or soup.find("h1") or soup.title
    title = (_text(name) if name else "") or url

    for tag in content.select(NOT_CONTENT):
        tag.decompose()
    for row in content.select("tr"):
        cells = [_text(cell) for cell in row.select("th, td")]
        row.string = " | ".join(cell for cell in cells if cell)
    for heading in content.select("h2, h3, h4"):
        text = _text(heading)
        level = heading.name.removeprefix("h")
        heading.replace_with(f"\n{HEADING_MARK}{level}{text}\n" if text else "\n")
    for block in content.select(BLOCKS):
        block.insert_before("\n")
        block.insert_after("\n")

    sections = [Section("", "")]
    skipping = False
    for line in content.get_text().splitlines():
        line = " ".join(line.split())
        if line.startswith(HEADING_MARK):
            level, text = line[1], line[2:]
            if level == "2":
                skipping = text.lower() in SKIPPED_SECTIONS
            sections.append(Section(text, ""))
        elif line and not skipping:
            last = sections[-1]
            sections[-1] = Section(last.heading, f"{last.text}\n{line}".strip())
    sections = [section for section in sections if section.text]
    if sum(len(section.text) for section in sections) < MIN_TEXT:
        raise EmptyPage(url)
    return Page(url, title, checked, sections)


class _Visitor:
    """Downloads pages one at a time, waiting between requests."""

    def __init__(self, client: httpx.Client, wait: Callable[[float], None]):
        self.client = client
        self.wait = wait
        self.waiting = False
        self.rules: dict[str, RobotFileParser | PageError] = {}

    def get(self, url: str) -> httpx.Response:
        if self.waiting:
            self.wait(SECONDS_BETWEEN_REQUESTS)
        self.waiting = True
        try:
            return self.client.get(url)
        except httpx.TransportError as error:
            raise PageError("no reply") from error

    def robots(self, url: str) -> RobotFileParser:
        site = "{0.scheme}://{0.netloc}".format(urlsplit(url))
        if site not in self.rules:
            self.rules[site] = self._read_robots(site)
        rules = self.rules[site]
        if isinstance(rules, PageError):
            raise rules
        return rules

    def _read_robots(self, site: str) -> RobotFileParser | PageError:
        rules = RobotFileParser()
        try:
            response = self.get(f"{site}/robots.txt")
        except PageError as error:
            return PageError(f"couldn't read robots.txt ({error})")
        if response.status_code in (404, 410):
            rules.parse([])
        elif response.status_code == 200:
            rules.parse(response.text.splitlines())
        else:
            return PageError(f"couldn't read robots.txt (HTTP {response.status_code})")
        return rules

    def html(self, url: str) -> str:
        host = urlsplit(url).netloc
        for _ in range(MAX_REDIRECTS):
            if not self.robots(url).can_fetch(USER_AGENT, url):
                raise PageError("blocked by robots.txt")
            response = self.get(url)
            if not response.has_redirect_location:
                break
            url = str(response.url.join(response.headers["Location"]))
            if urlsplit(url).netloc != host:
                raise PageError(f"redirected to {urlsplit(url).netloc}")
        else:
            raise PageError("too many redirects")
        if response.status_code == 403:
            raise PageError("the site refused automated access (HTTP 403)")
        if response.status_code != 200:
            raise PageError(f"HTTP {response.status_code}")
        if "html" not in response.headers.get("Content-Type", ""):
            raise PageError("not a web page")
        return response.text


def scrape_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30)


def scrape(
    urls: list[str],
    out: Path,
    client: httpx.Client,
    wait: Callable[[float], None] = time.sleep,
) -> list[tuple[str, str]]:
    """Save every page that can be read, and return (url, reason) for the rest.

    Saved pages whose URL is no longer listed are deleted. A page that fails this time
    keeps its earlier copy.
    """
    for page in load_pages(out):
        if page.url not in urls:
            page_path(page.url, out).unlink(missing_ok=True)
    visitor = _Visitor(client, wait)
    failures = []
    for number, url in enumerate(urls, start=1):
        try:
            page = extract(visitor.html(url), url, date.today().isoformat())
        except (PageError, EmptyPage) as error:
            reason = "no readable text" if isinstance(error, EmptyPage) else str(error)
            failures.append((url, reason))
            print(f"[{number}/{len(urls)}] not saved: {url} ({reason})")
        else:
            save_page(page, out)
            print(f"[{number}/{len(urls)}] {page.title}")
    return failures
