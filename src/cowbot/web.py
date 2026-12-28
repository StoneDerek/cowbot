"""The web page and the four routes behind it. Meant to run on your own computer only."""

import secrets
from dataclasses import asdict

from flask import Flask, Response, abort, jsonify, render_template, request, session

from cowbot.memory import Conversations, StoredTurn
from cowbot.rag import MAX_QUESTION, NOTICE, CowBot


def create_app(bot: CowBot, secret_key: str) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secret_key,
        SESSION_COOKIE_NAME="cowbot",
        SESSION_COOKIE_SAMESITE="Lax",
        TRUSTED_HOSTS=["localhost", "127.0.0.1"],
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    conversations = Conversations()

    def session_id() -> str:
        # The cookie holds only this ID. The conversation itself stays on the server.
        return session.setdefault("id", secrets.token_hex(16))

    @app.after_request
    def limit_page_to_own_files(response: Response) -> Response:
        policy = "default-src 'self'; frame-ancestors 'none'"
        response.headers["Content-Security-Policy"] = policy
        return response

    @app.get("/")
    def page() -> str:
        return render_template("index.html", notice=NOTICE, max_question=MAX_QUESTION)

    @app.get("/history")
    def history() -> Response:
        return jsonify([asdict(turn) for turn in conversations.get(session_id())])

    # /ask and /clear read JSON because other sites cannot send it here from a form.
    @app.post("/ask")
    def ask() -> Response:
        body = request.get_json()
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not question.strip():
            abort(400, "Send a question.")
        question = question.strip()
        answer = bot.ask(question, conversations.get(session_id()))
        if answer.status == "ok":
            turn = StoredTurn(question, answer.text, answer.sources)
            conversations.add(session_id(), turn)
        return jsonify(asdict(answer))

    @app.post("/clear")
    def clear() -> Response:
        request.get_json()
        conversations.clear(session_id())
        return jsonify({})

    return app
