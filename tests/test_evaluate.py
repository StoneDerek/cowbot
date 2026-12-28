import json

import pytest
from langchain_core.documents import Document

from cowbot import cli
from cowbot.config import ROOT, SAMPLE
from cowbot.evaluate import EvalResult, evaluate
from cowbot.index import load_pages

QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text())


def finds(*urls):
    return lambda question: [Document("text", metadata={"url": url}) for url in urls]


def test_counts_hits_and_lists_misses():
    questions = [
        {"question": "found", "expected_url": "/b"},
        {"question": "missed", "expected_url": "/z"},
    ]
    assert evaluate(questions, finds("/a", "/b")) == EvalResult(1, 2, ["missed"])


def test_eval_questions_match_indexed_pages():
    listed = (ROOT / "data" / "urls.txt").read_text().split()
    sample = [page.url for page in load_pages(SAMPLE)]
    assert len({question["question"] for question in QUESTIONS}) == 15
    assert {question["expected_url"] for question in QUESTIONS} <= {*listed, *sample}


class FakeIndex:
    def __init__(self, source, *urls):
        self.source = source
        self.search = finds(*urls)


def test_command_needs_the_full_index(monkeypatch, capsys):
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "ensure_index", lambda settings: FakeIndex("sample"))
    assert cli.main(["eval"]) == 1
    message = 'Eval needs the full index. Run "cowbot scrape" and "cowbot index" first.\n'
    assert capsys.readouterr().err == message


def test_command_reports_the_score(monkeypatch, capsys):
    index = FakeIndex("scraped", QUESTIONS[0]["expected_url"])
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "ensure_index", lambda settings: index)
    assert cli.main(["eval"]) == 0
    hits = sum(q["expected_url"] == QUESTIONS[0]["expected_url"] for q in QUESTIONS)
    out = capsys.readouterr().out
    assert f"The right page was found for {hits} of 15 questions." in out
    assert QUESTIONS[-1]["question"] in out


@pytest.mark.parametrize("command", ["serve", "chat", "index", "eval"])
def test_commands_explain_a_missing_key(monkeypatch, tmp_path, capsys, command):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.setattr("cowbot.config.ENV_FILE", tmp_path / "none")
    assert cli.main([command]) == 1
    assert "COHERE_API_KEY" in capsys.readouterr().err
