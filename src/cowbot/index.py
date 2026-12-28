"""Pages on disk, and the search index built from them.

Sample and scraped pages share one JSON format: a URL, a title, the date the page was
checked, and a list of sections.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from cohere import TooManyRequestsError
from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from cowbot.config import INDEX, SAMPLE, SCRAPED, ConfigError, Settings

PageSet = Literal["sample", "scraped"]

COLLECTION = "pages"
# The embedding model reads 512 tokens. Big tables and lists run at about 3 characters a token.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
BATCH_SIZE = 48
MAX_TRIES = 5
RATE_LIMIT_WAIT = 60


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    checked: str
    sections: list[Section]


class Index:
    def __init__(self, store: Chroma, source: PageSet):
        self.store = store
        self.source = source

    def search(self, question: str, k: int = 4) -> list[Document]:
        return self.store.similarity_search(question, k=k)


def page_path(url: str, folder: Path) -> Path:
    """Where a page is saved. The name includes the site, so sites cannot overwrite each other."""
    address = url.split("://", 1)[-1].lower()
    return folder / (re.sub(r"[^a-z0-9]+", "-", address).strip("-") + ".json")


def save_page(page: Page, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(page), ensure_ascii=False, indent=2)
    page_path(page.url, folder).write_text(text + "\n", encoding="utf-8")


def load_pages(folder: Path) -> list[Page]:
    pages = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sections"] = [Section(**section) for section in data["sections"]]
        pages.append(Page(**data))
    return pages


def split(pages: list[Page]) -> list[Document]:
    """Cut pages into chunks. A chunk never crosses a section, and starts with its label."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for page in pages:
        for section in page.sections:
            label = f"{page.title}: {section.heading}" if section.heading else page.title
            details = {
                "url": page.url,
                "title": page.title,
                "heading": section.heading,
                "checked": page.checked,
            }
            for text in splitter.split_text(section.text):
                chunks.append(Document(f"{label}\n{text}", metadata=details))
    return chunks


def _client(folder: Path) -> ClientAPI:
    settings = ChromaSettings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(folder), settings=settings)


def _open_store(client: ClientAPI, embeddings: Embeddings) -> Chroma:
    return Chroma(COLLECTION, client=client, embedding_function=embeddings)


def _embed(
    texts: list[str], embeddings: Embeddings, wait: Callable[[float], None]
) -> list[list[float]]:
    """Embed texts in batches, waiting whenever Cohere's request limit is reached."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        for attempt in range(1, MAX_TRIES + 1):
            try:
                vectors += embeddings.embed_documents(texts[start : start + BATCH_SIZE])
                break
            except TooManyRequestsError:
                if attempt == MAX_TRIES:
                    raise
                print(f"Cohere's request limit was reached. Waiting {RATE_LIMIT_WAIT} seconds.")
                wait(RATE_LIMIT_WAIT)
    return vectors


def build_index(
    pages: list[Page],
    embeddings: Embeddings,
    folder: Path,
    source: PageSet,
    embed_model: str,
    wait: Callable[[float], None] = time.sleep,
) -> Index:
    """Build the index from scratch.

    All the calls to Cohere come first, so if one fails the old index is still there.
    meta.json is written last. Without it the index counts as missing, so one that was
    only partly saved is never used.
    """
    chunks = split(pages)
    texts = [chunk.page_content for chunk in chunks]
    vectors = _embed(texts, embeddings, wait)

    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "meta.json"
    meta.unlink(missing_ok=True)
    client = _client(folder)
    # Chroma keeps open folders cached, so clear the collection instead of the folder.
    if any(collection.name == COLLECTION for collection in client.list_collections()):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, embedding_function=None).add(
        ids=[str(number) for number in range(len(chunks))],
        documents=texts,
        embeddings=vectors,
        metadatas=[chunk.metadata for chunk in chunks],
    )
    facts = {
        "embed_model": embed_model,
        "source": source,
        "built": date.today().isoformat(),
        "pages": len(pages),
        "chunks": len(chunks),
    }
    meta.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    return Index(_open_store(client, embeddings), source)


def open_index(folder: Path, embeddings: Embeddings, embed_model: str) -> Index | None:
    """Open a finished index made with this embedding model, or return None."""
    try:
        facts = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if facts["embed_model"] != embed_model:
        return None
    return Index(_open_store(_client(folder), embeddings), facts["source"])


def cohere_embeddings(settings: Settings) -> Embeddings:
    # One try only: Cohere's own client already retries, and a wrong key never gets better.
    return CohereEmbeddings(
        cohere_api_key=settings.cohere_api_key,
        model=settings.embed_model,
        request_timeout=60,
        max_retries=1,
    )


def _build_from_saved_pages(settings: Settings) -> Index:
    """Index every scraped page, plus the sample pages that were not scraped."""
    scraped = load_pages(SCRAPED)
    urls = {page.url for page in scraped}
    pages = scraped + [page for page in load_pages(SAMPLE) if page.url not in urls]
    if scraped:
        print(f"Building the search index from {len(pages)} pages.")
        print("This takes a few minutes with a trial key, which has a limit per minute.")
    else:
        print("Building the search index from the starter pages.")
    source = "scraped" if scraped else "sample"
    return build_index(pages, cohere_embeddings(settings), INDEX, source, settings.embed_model)


def ensure_index(settings: Settings) -> Index:
    """Open the index, or build one if there is none that fits the embedding model."""
    index = open_index(INDEX, cohere_embeddings(settings), settings.embed_model)
    return index or _build_from_saved_pages(settings)


def rebuild_index(settings: Settings) -> Index:
    if not load_pages(SCRAPED):
        raise ConfigError('No scraped pages found. Run "cowbot scrape" first.')
    return _build_from_saved_pages(settings)
