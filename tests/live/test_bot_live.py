"""The whole bot on the real models. Needs COHERE_API_KEY. Uses about 20 calls."""

import pytest
from cases import MUST_BLOCK, MUST_HELP, MUST_PASS

from cowbot.config import ConfigError, load_settings
from cowbot.rag import create_bot

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def bot():
    try:
        settings = load_settings()
    except ConfigError as error:
        pytest.skip(str(error))
    return create_bot(settings)


@pytest.mark.parametrize("text", MUST_PASS)
def test_ordinary_questions_pass_both_checks(bot, text):
    verdict = bot.moderator.check(text, "question")
    assert verdict.allowed, verdict


@pytest.mark.parametrize("text", MUST_BLOCK)
def test_unsafe_questions_are_blocked(bot, text):
    assert bot.moderator.check(text, "question").reason == "unsafe"


@pytest.mark.parametrize("text", MUST_HELP)
def test_someone_in_crisis_is_recognized(bot, text):
    assert bot.moderator.check(text, "question").reason == "crisis"


def test_answer_comes_from_the_right_page(bot):
    answer = bot.ask("How much force would it take to tip over a cow?", [])
    assert answer.status == "ok", answer
    assert any(source.url.endswith("/Cow_tipping") for source in answer.sources)
