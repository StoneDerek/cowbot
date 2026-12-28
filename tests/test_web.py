import socket

import pytest
from fakes import ScriptedBot

from cowbot import cli
from cowbot.rag import Answer, Source, Turn
from cowbot.web import create_app

SOURCE = {"title": "Jersey cattle", "url": "https://x/jersey", "checked": "2025-07-31"}
GOOD = Answer("ok", "Rich milk.", [Source(**SOURCE)])


def client_for(*answers):
    bot = ScriptedBot(*answers)
    return create_app(bot, "test-key").test_client(), bot


@pytest.fixture
def client():
    return client_for()[0]


def test_answer_and_its_pages_are_returned():
    client, _ = client_for(GOOD)
    reply = client.post("/ask", json={"question": " jerseys? "})
    assert reply.json == {"status": "ok", "text": "Rich milk.", "sources": [SOURCE]}


def test_history_survives_a_reload_and_clear_empties_it():
    client, _ = client_for(GOOD)
    client.post("/ask", json={"question": "jerseys?"})
    assert client.get("/history").json == [
        {"question": "jerseys?", "answer": "Rich milk.", "sources": [SOURCE]}
    ]
    assert client.post("/clear", json={}).status_code == 200
    assert client.get("/history").json == []


def test_earlier_turns_are_given_to_the_bot():
    client, bot = client_for(GOOD, GOOD)
    client.post("/ask", json={"question": "one"})
    client.post("/ask", json={"question": "two"})
    question, history = bot.asked[1]
    assert question == "two"
    assert [(t.question, t.answer) for t in history] == [("one", "Rich milk.")]
    assert isinstance(history[0], Turn)


def test_two_browsers_do_not_share_a_conversation():
    app = create_app(ScriptedBot(), "test-key")
    one, two = app.test_client(), app.test_client()
    one.post("/ask", json={"question": "hi"})
    assert two.get("/history").json == []


@pytest.mark.parametrize("status", ["blocked", "error"])
def test_only_good_answers_are_remembered(status):
    client, _ = client_for(Answer(status, "no"))
    assert client.post("/ask", json={"question": "x"}).json["status"] == status
    assert client.get("/history").json == []


@pytest.mark.parametrize("body", [{}, {"question": "  "}, {"question": 5}, ["x"]])
def test_request_without_a_question_is_refused(body):
    client, bot = client_for()
    assert client.post("/ask", json=body).status_code == 400
    assert bot.asked == []


def test_no_debug_page_form_posts_or_foreign_hosts(client):
    assert client.get("/debug/session").status_code == 404
    assert client.post("/ask", data={"question": "hi"}).status_code == 415
    assert client.post("/clear").status_code == 415
    assert client.get("/", headers={"Host": "evil.test"}).status_code == 400
    assert client.get("/", headers={"Host": "127.0.0.1:8000"}).status_code == 200


def test_cookie_stays_small_and_hidden_from_scripts():
    client, _ = client_for(*[Answer("ok", "x" * 5000)] * 6)
    for _ in range(6):
        client.post("/ask", json={"question": "q"})
    cookie = client.get_cookie("cowbot")
    assert len(cookie.value) < 200
    assert cookie.http_only and cookie.same_site == "Lax"


def test_page_only_loads_its_own_files(client):
    reply = client.get("/")
    assert "default-src 'self'" in reply.headers["Content-Security-Policy"]
    assert "http" not in reply.text


def test_serve_checks_the_port_first(monkeypatch, capsys):
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "create_bot", lambda settings: pytest.fail("loaded too early"))
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        assert cli.main(["serve", "--port", str(port)]) == 1
    expected = f"Port {port} is in use. Try: cowbot serve --port {port + 1}\n"
    assert capsys.readouterr().err == expected


def test_serve_is_private_to_this_computer(monkeypatch):
    seen = {}
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setattr(cli, "create_bot", lambda settings: ScriptedBot())
    monkeypatch.setattr("flask.Flask.run", lambda self, **options: seen.update(options))
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    assert cli.main(["serve", "--port", str(port)]) == 0
    assert seen == {"host": "127.0.0.1", "port": port, "debug": False}
