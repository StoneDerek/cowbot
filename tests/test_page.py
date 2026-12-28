"""The chat page in a real browser, with a scripted bot behind it.

Set CHROMIUM_PATH to use an installed Chromium instead of Playwright's own.
"""

import os
import threading

import pytest
from fakes import ScriptedBot
from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

from cowbot.rag import NOTICE, Answer, Source
from cowbot.web import create_app

PAYLOAD = '<img src=x onerror="window.hacked=1"><script>window.hacked=1</script>'


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        yield browser
        browser.close()


@pytest.fixture
def open_page(browser):
    """Start a server around a bot and open its page. Every page and server is closed after."""
    started = []

    def open_for(bot):
        server = make_server("127.0.0.1", 0, create_app(bot, "test-key"), threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        page = browser.new_context().new_page()
        started.append((server, page))
        page.set_default_timeout(5000)
        page.goto(f"http://127.0.0.1:{server.port}/")
        return page

    yield open_for
    for server, page in started:
        page.context.close()
        server.shutdown()


def send(page, question):
    page.fill("#inputBox", question)
    page.press("#inputBox", "Enter")


def test_answer_is_formatted_and_lists_its_pages(open_page):
    source = Source("Rumen", "https://x/rumen", "2025-07-31")
    page = open_page(ScriptedBot(Answer("ok", "They have **one stomach**.", [source])))
    send(page, "stomachs?")
    expect(page.locator(".bot strong")).to_have_text("one stomach")
    expect(page.locator(".user")).to_have_text("stomachs?")
    expect(page.locator(".sources")).to_contain_text("Pages searched")
    link = page.locator(".sources a")
    expect(link).to_have_text("Rumen")
    expect(page.locator(".sources")).to_contain_text("checked 2025-07-31")
    expect(link).to_have_attribute("href", "https://x/rumen")
    expect(page.locator("#inputBox")).to_have_value("")


def test_script_tags_do_not_run(open_page):
    title = Source(PAYLOAD, "javascript:window.hacked=1", "2025-07-31")
    page = open_page(ScriptedBot(Answer("ok", PAYLOAD + " [x](javascript:alert(1))", [title])))
    send(page, PAYLOAD)
    expect(page.locator(".user")).to_have_text(PAYLOAD)
    expect(page.locator(".bot")).to_be_visible()
    assert page.locator("#messages img, #messages script").count() == 0
    assert page.locator("#messages a[href^=javascript]").count() == 0
    assert page.evaluate("window.hacked") is None


@pytest.mark.parametrize("answer", [Answer("error", "It broke."), ValueError("crash")])
def test_failed_question_stays_in_the_box(open_page, answer):
    page = open_page(ScriptedBot(answer))
    send(page, "my question")
    expect(page.locator(".error")).to_be_visible()
    expect(page.locator("#inputBox")).to_have_value("my question")
    expect(page.locator(".user")).to_have_count(0)
    page.press("#inputBox", "Enter")
    expect(page.locator(".bot")).to_have_text("re: my question")
    expect(page.locator(".error")).to_have_count(0)


def test_blocked_question_shows_the_message(open_page):
    page = open_page(ScriptedBot(Answer("blocked", "Call 911.")))
    send(page, "x")
    expect(page.locator(".bot")).to_have_text("Call 911.")


def test_nothing_can_be_sent_while_waiting(open_page):
    release = threading.Event()

    class SlowBot(ScriptedBot):
        def ask(self, question, history):
            release.wait(5)
            return super().ask(question, history)

    bot = SlowBot()
    page = open_page(bot)
    send(page, "one")
    expect(page.locator("#sendButton")).to_be_disabled()
    expect(page.locator("#clearButton")).to_be_disabled()
    send(page, "two")
    release.set()
    expect(page.locator(".bot")).to_have_text("re: one")
    expect(page.locator("#sendButton")).to_be_enabled()
    expect(page.locator("#inputBox")).to_have_value("two")
    assert [question for question, _ in bot.asked] == ["one"]


def test_reload_keeps_the_chat_and_clear_empties_it(open_page):
    page = open_page(ScriptedBot())
    send(page, "hello")
    expect(page.locator(".bot")).to_have_text("re: hello")
    page.reload()
    expect(page.locator(".user")).to_have_text("hello")
    expect(page.locator(".bot")).to_have_text("re: hello")
    page.click("#clearButton")
    expect(page.locator(".user, .bot")).to_have_count(0)
    page.reload()
    expect(page.locator("#mainLogo")).to_be_visible()
    expect(page.locator(".user, .bot")).to_have_count(0)


def test_reopened_chat_starts_at_the_latest_question(open_page):
    long = Answer("ok", "line\n\n" * 60)
    page = open_page(ScriptedBot(long, long))
    for question in ("first", "second"):
        send(page, question)
        expect(page.locator("#sendButton")).to_be_enabled()
    tab = page.context.new_page()
    tab.goto(page.url)
    expect(tab.locator(".bot")).to_have_count(2)
    expect(tab.locator("#sendButton")).to_be_enabled()
    assert 0 <= tab.locator(".user").last.bounding_box()["y"] < 100


def test_logo_fonts_and_notice_show(open_page):
    page = open_page(ScriptedBot())
    expect(page.get_by_text(NOTICE)).to_be_visible()
    assert page.evaluate("document.querySelector('#mainLogo').naturalWidth") == 640
    fonts = page.evaluate(
        "Promise.all([...document.fonts].map(f => f.load())).then(all => all.map(f => f.status))"
    )
    assert fonts == ["loaded", "loaded"]


def test_nothing_overflows_on_a_phone(open_page):
    table = "|" + "column|" * 12 + "\n|" + "-|" * 12 + "\n|" + "value|" * 12
    page = open_page(ScriptedBot(Answer("ok", "w" * 200 + "\n\n" + table)))
    page.set_viewport_size({"width": 360, "height": 640})
    send(page, "x" * 200)
    expect(page.locator(".bot table")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 360
