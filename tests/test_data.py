"""The sample pages and URL list ship with the repo, so they must be safe to publish."""

import re
from urllib.parse import unquote

from cowbot.config import ROOT
from cowbot.index import load_pages

SAMPLE = load_pages(ROOT / "data" / "sample")
URLS = (ROOT / "data" / "urls.txt").read_text(encoding="utf-8").split()
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def test_urls_are_unique_wikipedia_articles():
    assert len(URLS) == len({unquote(url) for url in URLS})
    assert all(url.startswith("https://en.wikipedia.org/wiki/") for url in URLS)


def test_sample_is_eight_listed_pages():
    assert len(SAMPLE) == 8
    assert {page.url for page in SAMPLE} <= set(URLS)
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\d", page.checked) for page in SAMPLE)


def test_sample_license_names_every_page():
    notice = (ROOT / "data" / "sample" / "README.md").read_text(encoding="utf-8")
    assert LICENSE in notice
    assert all(f"[{page.title}]({page.url})" in notice for page in SAMPLE)
