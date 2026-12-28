import pytest

from cowbot import cli, config
from cowbot.config import ConfigError, load_settings


def test_defaults():
    s = load_settings({"COHERE_API_KEY": "k"})
    assert (s.chat_model, s.moderation_model, s.embed_model) == (
        "command-a-plus-05-2026",
        "command-a-plus-05-2026",
        "embed-english-v3.0",
    )
    assert len(s.secret_key) == 64


def test_models_can_be_changed():
    s = load_settings(
        {
            "COHERE_API_KEY": " k ",
            "COWBOT_CHAT_MODEL": "a",
            "COWBOT_MODERATION_MODEL": "b",
            "COWBOT_EMBED_MODEL": "c",
            "COWBOT_SECRET_KEY": "d",
        }
    )
    assert (s.cohere_api_key, s.chat_model, s.moderation_model, s.embed_model, s.secret_key) == (
        "k",
        "a",
        "b",
        "c",
        "d",
    )


@pytest.mark.parametrize("env", [{}, {"COHERE_API_KEY": "  "}])
def test_missing_key_says_what_to_do(env):
    with pytest.raises(ConfigError, match=r"COHERE_API_KEY.*\.env"):
        load_settings(env)


def test_key_is_read_from_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    (tmp_path / ".env").write_text("COHERE_API_KEY=from-file\n")
    assert load_settings().cohere_api_key == "from-file"
    monkeypatch.delenv("COHERE_API_KEY", raising=False)


def test_config_errors_have_no_traceback(monkeypatch, capsys):
    def broken(args):
        raise ConfigError("fix this")

    monkeypatch.setitem(cli.COMMANDS, "broken", cli.Command("Test only.", broken))
    assert cli.main(["broken"]) == 1
    assert capsys.readouterr().err == "fix this\n"
