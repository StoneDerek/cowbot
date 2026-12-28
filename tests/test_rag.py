from types import SimpleNamespace

import cohere
import httpx
import pytest
from fakes import FakeChat, FakeLocalCheck
from langchain_core.documents import Document

from cowbot import rag
from cowbot.config import load_settings
from cowbot.moderation import (
    BLOCKED_ANSWER,
    BLOCKED_QUESTION,
    CRISIS_HELP,
    UNAVAILABLE,
    Verdict,
)
from cowbot.rag import CowBot, Source, Turn, create_bot


class Rules:
    """A moderator that allows everything except the kind it is told to refuse."""

    def __init__(self, refuse=None, verdict=None):
        self.refuse, self.verdict = refuse, verdict or Verdict(False, "unsafe")

    def check(self, text, kind):
        return self.verdict if kind == self.refuse else Verdict(True, "ok")


def docs(*urls):
    facts = [{"url": u, "title": u.upper(), "checked": "2026-01-02"} for u in urls]
    return [Document(f"text of {fact['url']}", metadata=fact) for fact in facts]


class Search:
    def __init__(self, *urls):
        self.urls, self.calls = urls, 0

    def __call__(self, question):
        self.calls += 1
        return docs(*self.urls)


def test_answer_comes_with_its_pages():
    answer = CowBot(Search("/a"), FakeChat(reply="They have **one stomach**."), Rules()).ask(
        "x", []
    )
    assert (answer.status, answer.text) == ("ok", "They have **one stomach**.")
    assert answer.sources == [Source("/A", "/a", "2026-01-02")]


def test_sources_are_unique_and_in_order():
    answer = CowBot(Search("/a", "/b", "/a"), FakeChat(), Rules()).ask("x", [])
    assert [s.url for s in answer.sources] == ["/a", "/b"]


def test_blocked_question_never_reaches_the_answering_model():
    search, chat = Search("/a"), FakeChat(prompts=[])
    answer = CowBot(search, chat, Rules(refuse="question")).ask("x", [])
    assert (answer.status, answer.text, answer.sources) == ("blocked", BLOCKED_QUESTION, [])
    assert search.calls == 0 and chat.prompts == []


def test_someone_in_crisis_gets_help_first():
    chat = FakeChat(prompts=[])
    answer = CowBot(Search("/a"), chat, Rules("question", Verdict(False, "crisis"))).ask("x", [])
    assert (answer.status, answer.text, answer.sources) == ("blocked", CRISIS_HELP, [])
    assert chat.prompts == []


def test_blocked_answer_is_not_shown():
    answer = CowBot(Search("/a"), FakeChat(reply="bad"), Rules(refuse="answer")).ask("x", [])
    assert (answer.status, answer.text, answer.sources) == ("blocked", BLOCKED_ANSWER, [])


def test_broken_safety_check_is_an_error_not_a_block():
    down = Verdict(False, "unavailable", RuntimeError("boom"))
    answer = CowBot(Search("/a"), FakeChat(), Rules("question", down)).ask("x", [])
    assert (answer.status, answer.text) == ("error", UNAVAILABLE)


def test_safety_check_hitting_the_request_limit_says_so():
    down = Verdict(False, "unavailable", cohere.TooManyRequestsError(body={}))
    answer = CowBot(Search("/a"), FakeChat(), Rules("question", down)).ask("x", [])
    assert "limit" in answer.text and "988" in answer.text


def test_question_appears_once_with_context_and_history():
    chat = FakeChat(prompts=[])
    history = [Turn("Hi", "Hello there")]
    CowBot(Search("/a"), chat, Rules()).ask("What about {the} calf?", history)
    prompt = "\n".join(str(m.content) for m in chat.prompts[0])
    assert prompt.count("What about {the} calf?") == 1
    assert "Hello there" in prompt and "text of /a" in prompt
    assert "checked 2026-01-02" in prompt and "988" in prompt


def test_real_bot_uses_both_safety_checks(monkeypatch):
    replies = {"mod": "UNSAFE", "chat": "an answer"}
    local = FakeLocalCheck()
    monkeypatch.setattr(rag, "ChatCohere", lambda model, **options: FakeChat(reply=replies[model]))
    monkeypatch.setattr(rag, "load_koala", lambda folder: local)
    index = SimpleNamespace(search=Search("/a"))
    monkeypatch.setattr(rag, "ensure_index", lambda settings: index)
    names = {"COWBOT_CHAT_MODEL": "chat", "COWBOT_MODERATION_MODEL": "mod"}
    settings = load_settings({"COHERE_API_KEY": "k", **names})
    assert create_bot(settings).ask("x", []).status == "blocked"
    replies["mod"] = "SAFE"
    assert create_bot(settings).ask("x", []).status == "ok"
    local.result = False
    assert create_bot(settings).ask("x", []).status == "blocked"


@pytest.mark.parametrize(
    "error,words",
    [
        (cohere.UnauthorizedError(body={}), "API key"),
        (cohere.TooManyRequestsError(body={}), "limit"),
        (cohere.NotFoundError(body={}), "model"),
        (httpx.ReadTimeout("t"), "too long"),
        (httpx.ConnectError("t"), "reach Cohere"),
        (ValueError("secret detail"), "Something went wrong"),
    ],
)
def test_errors_are_plain(error, words):
    answer = CowBot(Search("/a"), FakeChat(reply=error), Rules()).ask("x", [])
    assert (answer.status, answer.sources) == ("error", [])
    assert words in answer.text and "secret detail" not in answer.text


def test_very_long_questions_are_refused_before_any_call():
    search = Search("/a")
    answer = CowBot(search, FakeChat(), Rules()).ask("x" * 2001, [])
    assert (answer.status, search.calls) == ("error", 0)
    assert "2,000" in answer.text


def test_empty_model_reply_is_an_error():
    answer = CowBot(Search("/a"), FakeChat(reply="  "), Rules()).ask("x", [])
    assert answer.status == "error"
