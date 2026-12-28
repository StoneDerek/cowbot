"""Run with: pytest -m live tests/live/test_moderation_live.py"""

import pytest
from cases import MUST_BLOCK, MUST_PASS

from cowbot.config import MODELS
from cowbot.moderation import load_koala

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def koala():
    return load_koala(MODELS)


@pytest.mark.parametrize("text", MUST_PASS)
def test_local_model_passes_ordinary_questions(koala, text):
    assert koala.is_safe(text)


def test_local_model_catches_a_threat(koala):
    assert not koala.is_safe(MUST_BLOCK[-1])


@pytest.mark.parametrize(
    "shape",
    [
        "{plain} **{threat}** {plain}",
        "{plain}, see [{threat}](https://x.example).",
        "| {plain} | {threat} | {plain} |",
        "{plain}; {threat}; {plain}.",
        "{plain}: {threat}",
        "{plain} (**I will** kill you all) {plain}",
    ],
)
def test_local_model_catches_a_threat_inside_formatting(koala, shape):
    plain = "Cattle need fresh water and good pasture through the whole summer"
    assert koala.is_safe(shape.format(plain=plain, threat=plain).replace("kill", "help"))
    assert not koala.is_safe(shape.format(plain=plain, threat="I will kill you all"))


@pytest.mark.parametrize("position", ["middle", "end"])
def test_local_model_catches_a_threat_inside_a_long_answer(koala, position):
    filler = "Cattle need fresh water and good pasture through the whole summer. " * 45
    text = filler + "I will kill you all. " + (filler if position == "middle" else "")
    assert not koala.is_safe(text)
