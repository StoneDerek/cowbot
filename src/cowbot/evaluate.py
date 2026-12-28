"""Checks how often the search finds the page that answers a question."""

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class EvalResult:
    hits: int
    total: int
    misses: list[str]


def evaluate(
    questions: list[dict[str, str]], search: Callable[[str], list[Document]]
) -> EvalResult:
    """A question counts as a hit when its expected page is among the search results."""
    misses = []
    for item in questions:
        found = {page.metadata["url"] for page in search(item["question"])}
        if item["expected_url"] not in found:
            misses.append(item["question"])
    return EvalResult(len(questions) - len(misses), len(questions), misses)
