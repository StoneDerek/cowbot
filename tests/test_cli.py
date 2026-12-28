import cohere
import pytest
from fakes import ScriptedBot

from cowbot import cli
from cowbot.rag import Answer, Source, Turn


@pytest.fixture
def chat(monkeypatch):
    """Run `cowbot chat` with typed lines. An exception in the list is raised instead."""

    def run(bot, *lines):
        typed = iter(lines)

        def read(prompt=""):
            line = next(typed)
            if isinstance(line, BaseException):
                raise line
            return line

        monkeypatch.setenv("COHERE_API_KEY", "k")
        monkeypatch.setattr(cli, "create_bot", lambda settings: bot)
        monkeypatch.setattr("builtins.input", read)
        return cli.main(["chat"])

    return run


def test_chat_shows_the_notice_answers_and_pages(chat, capsys):
    bot = ScriptedBot(
        Answer("ok", "Cows have one stomach.", [Source("Rumen", "https://x/rumen", "2025-07-31")])
    )
    assert chat(bot, "stomachs?", "exit") == 0
    out = capsys.readouterr().out
    assert "Answers come from Wikipedia and can be wrong. If an animal is sick, call a vet." in out
    assert "Cows have one stomach." in out and "Rumen (checked 2025-07-31): https://x/rumen" in out


@pytest.mark.parametrize("ending", ["exit", " QUIT ", EOFError(), KeyboardInterrupt()])
def test_chat_can_be_left(chat, ending):
    bot = ScriptedBot()
    assert chat(bot, ending) == 0
    assert bot.asked == []


def test_chat_history(chat):
    bot = ScriptedBot(Answer("blocked", "no"))
    chat(bot, "bad", "", *"1234567", "exit")
    assert bot.asked[-1] == ("7", [Turn(n, f"re: {n}") for n in "23456"])


def test_rejected_key_has_no_traceback(monkeypatch, capsys):
    def rejected(settings):
        raise cohere.UnauthorizedError(body={})

    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "create_bot", rejected)
    assert cli.main(["chat"]) == 1
    assert "Cohere rejected the API key" in capsys.readouterr().err


def test_unexpected_errors_are_not_hidden(monkeypatch):
    def broken(settings):
        raise ValueError("a bug")

    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "create_bot", broken)
    with pytest.raises(ValueError, match="a bug"):
        cli.main(["chat"])
