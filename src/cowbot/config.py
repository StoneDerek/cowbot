"""Paths and settings. Settings come from the environment or the .env file."""

import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
VAR = ROOT / "var"
SAMPLE = ROOT / "data" / "sample"
URLS = ROOT / "data" / "urls.txt"
QUESTIONS = ROOT / "eval" / "questions.json"
SCRAPED = VAR / "scraped"
INDEX = VAR / "index"
MODELS = VAR / "models"
ENV_FILE = ROOT / ".env"


class ConfigError(Exception):
    """A problem the person running CowBot can fix. The message says how."""


@dataclass(frozen=True)
class Settings:
    cohere_api_key: str = field(repr=False)
    chat_model: str
    moderation_model: str
    embed_model: str
    secret_key: str = field(repr=False)


def load_settings(env: Mapping[str, str | None] | None = None) -> Settings:
    if env is None:
        env = {**dotenv_values(ENV_FILE), **os.environ}

    def read(name: str, default: str = "") -> str:
        return (env.get(name) or "").strip() or default

    key = read("COHERE_API_KEY")
    if not key:
        raise ConfigError(
            "COHERE_API_KEY is not set. Copy .env.example to .env and paste your key. "
            "Free keys: https://dashboard.cohere.com/api-keys"
        )
    return Settings(
        cohere_api_key=key,
        chat_model=read("COWBOT_CHAT_MODEL", "command-a-plus-05-2026"),
        moderation_model=read("COWBOT_MODERATION_MODEL", "command-a-plus-05-2026"),
        embed_model=read("COWBOT_EMBED_MODEL", "embed-english-v3.0"),
        secret_key=read("COWBOT_SECRET_KEY") or secrets.token_hex(32),
    )
