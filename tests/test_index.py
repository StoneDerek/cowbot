import cohere
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from cowbot import index as index_module
from cowbot.cli import main
from cowbot.config import SAMPLE, load_settings
from cowbot.index import (
    Page,
    Section,
    build_index,
    cohere_embeddings,
    ensure_index,
    load_pages,
    open_index,
    save_page,
    split,
)

PAGES = [
    Page("https://x/jersey", "Jersey cattle", "2025-07-31", [Section("Milk", "The milk is rich.")]),
    Page("https://x/forms", "Forms", "2025-07-31", [Section("Petitions", "Use OASIS.")]),
]
EMBEDDINGS = DeterministicFakeEmbedding(size=32)


class Failing(Embeddings):
    """Real fake embeddings, but the first `times` calls raise `error`."""

    def __init__(self, error, times=1):
        self.error, self.times = error, times

    def embed_documents(self, texts):
        if self.times:
            self.times -= 1
            raise self.error
        return EMBEDDINGS.embed_documents(texts)

    def embed_query(self, text):
        return EMBEDDINGS.embed_query(text)


def rate_limited():
    return cohere.TooManyRequestsError(body={"message": "slow down"})


def test_split_keeps_page_title_and_section():
    chunk = split(PAGES)[0]
    assert chunk.metadata == {
        "url": "https://x/jersey",
        "title": "Jersey cattle",
        "heading": "Milk",
        "checked": "2025-07-31",
    }
    assert chunk.page_content == "Jersey cattle: Milk\nThe milk is rich."


def test_split_labels_every_chunk():
    page = Page("https://x/a", "A", "2025-07-31", [Section("One", "x " * 3000), Section("", "y")])
    chunks = split([page])
    assert all(c.page_content.startswith("A: One\nx") for c in chunks[:-1]) and len(chunks) > 3
    assert chunks[-1].page_content == "A\ny"


def test_pages_survive_saving_and_loading(tmp_path):
    for page in PAGES:
        save_page(page, tmp_path)
    assert sorted(load_pages(tmp_path), key=lambda p: p.url) == sorted(PAGES, key=lambda p: p.url)


def test_finished_index_can_be_reopened_and_searched(tmp_path):
    build_index(PAGES, EMBEDDINGS, tmp_path, "sample", "m")
    index = open_index(tmp_path, EMBEDDINGS, "m")
    assert index.source == "sample"
    found = index.search("Jersey cattle: Milk\nThe milk is rich.", k=1)
    assert found[0].metadata["url"] == "https://x/jersey"


def test_rebuilding_replaces_the_old_pages(tmp_path):
    build_index(PAGES, EMBEDDINGS, tmp_path, "sample", "m")
    index = build_index(PAGES[:1], EMBEDDINGS, tmp_path, "scraped", "m")
    assert index.source == "scraped"
    assert {d.metadata["url"] for d in index.search("x", k=10)} == {"https://x/jersey"}


def test_missing_index_is_none(tmp_path):
    assert open_index(tmp_path / "none", EMBEDDINGS, "m") is None


def test_unfinished_build_is_not_opened(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        build_index(PAGES, Failing(KeyboardInterrupt()), tmp_path, "sample", "m")
    assert open_index(tmp_path, EMBEDDINGS, "m") is None


def test_failed_rebuild_keeps_the_old_index(tmp_path):
    build_index(PAGES, EMBEDDINGS, tmp_path, "sample", "m")
    with pytest.raises(KeyboardInterrupt):
        build_index(PAGES[:1], Failing(KeyboardInterrupt()), tmp_path, "scraped", "m")
    index = open_index(tmp_path, EMBEDDINGS, "m")
    assert index.source == "sample" and len(index.search("x", k=10)) == 2


def test_partly_saved_index_is_not_opened(tmp_path, monkeypatch):
    build_index(PAGES, EMBEDDINGS, tmp_path, "sample", "m")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("chromadb.api.models.Collection.Collection.add", interrupted)
    monkeypatch.setattr("chromadb.api.models.Collection.Collection.upsert", interrupted)
    with pytest.raises(KeyboardInterrupt):
        build_index(PAGES, EMBEDDINGS, tmp_path, "scraped", "m")
    assert open_index(tmp_path, EMBEDDINGS, "m") is None


def test_index_from_another_embedding_model_is_not_opened(tmp_path):
    build_index(PAGES, EMBEDDINGS, tmp_path, "sample", "model-a")
    assert open_index(tmp_path, EMBEDDINGS, "model-b") is None


def test_rate_limit_waits_then_continues(tmp_path):
    waits = []
    build_index(PAGES, Failing(rate_limited()), tmp_path, "sample", "m", wait=waits.append)
    assert waits == [60]
    assert open_index(tmp_path, EMBEDDINGS, "m") is not None


def test_rate_limit_gives_up_after_five_tries(tmp_path):
    waits = []
    with pytest.raises(cohere.TooManyRequestsError):
        build_index(PAGES, Failing(rate_limited(), 99), tmp_path, "sample", "m", wait=waits.append)
    assert len(waits) == 4


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Point CowBot at empty runtime folders, a key, and fake embeddings."""
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(index_module, "INDEX", tmp_path / "index")
    monkeypatch.setattr(index_module, "SCRAPED", tmp_path / "scraped")
    monkeypatch.setattr(index_module, "cohere_embeddings", lambda settings: EMBEDDINGS)
    return tmp_path


def test_first_start_builds_the_sample_index_once(folders, capsys):
    settings = load_settings({"COHERE_API_KEY": "k"})
    assert ensure_index(settings).source == "sample"
    assert "starter" in capsys.readouterr().out
    assert ensure_index(settings).source == "sample"
    assert capsys.readouterr().out == ""


def test_index_command_needs_scraped_pages(folders, capsys):
    assert main(["index"]) == 1
    assert capsys.readouterr().err == 'No scraped pages found. Run "cowbot scrape" first.\n'


def test_index_command_prefers_scraped_pages_over_samples(folders):
    sample = load_pages(SAMPLE)
    save_page(Page("https://x/new", "New", "2026-01-01", [Section("", "n")]), folders / "scraped")
    fresh = Page(sample[0].url, "Fresh", "2026-01-01", [Section("", "f")])
    save_page(fresh, folders / "scraped")
    assert main(["index"]) == 0
    index = ensure_index(load_settings({"COHERE_API_KEY": "k"}))
    titles = {d.metadata["title"] for d in index.search("x", k=99)}
    assert index.source == "scraped"
    assert titles == {"New", "Fresh"} | {p.title for p in sample[1:]}


def test_changing_the_embedding_model_keeps_the_scraped_pages(folders):
    save_page(Page("https://x/new", "New", "2026-01-01", [Section("", "n")]), folders / "scraped")
    assert main(["index"]) == 0
    index = ensure_index(load_settings({"COHERE_API_KEY": "k", "COWBOT_EMBED_MODEL": "other"}))
    assert index.source == "scraped"
    assert "New" in {d.metadata["title"] for d in index.search("x", k=99)}


def test_rejected_key_is_reported_after_one_try():
    assert cohere_embeddings(load_settings({"COHERE_API_KEY": "k"})).max_retries == 1
