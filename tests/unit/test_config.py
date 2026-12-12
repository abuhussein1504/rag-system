from typing import Any

import pytest
from pydantic import ValidationError

from src.config import Settings

BASE = dict(
    APP_NAME="t",
    APP_VERSION="0",
    FILE_ALLOWED_TYPES=["txt"],
    FILE_MAX_SIZE=1,
    DATA_DIR="d",
    FILE_DEFAULT_CHUNK_SIZE=100,
    FILE_DEFAULT_OVERLAP_SIZE=10,
    EMBEDDING_BACKEND="remote",
    EMBEDDING_MODEL_ID="m",
    EMBEDDING_MODEL_SIZE=8,
    REMOTE_EMBEDDER_URL="http://embedder.test",
    VECTOR_DB_BACKEND="qdrant",
    VECTOR_DB_PATH="p",
)


def test_valid_settings():
    assert Settings(**{"_env_file": None, **BASE}).FILE_DEFAULT_OVERLAP_SIZE == 10


def test_defaults_apply_when_only_embedder_url_is_given(monkeypatch):
    for key in (
        "APP_NAME",
        "APP_VERSION",
        "DATA_DIR",
        "FILE_ALLOWED_TYPES",
        "FILE_MAX_SIZE",
        "FILE_DEFAULT_CHUNK_SIZE",
        "FILE_DEFAULT_OVERLAP_SIZE",
        "EMBEDDING_BACKEND",
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_MODEL_SIZE",
        "REMOTE_EMBEDDER_URL",
        "VECTOR_DB_BACKEND",
        "VECTOR_DB_PATH",
    ):
        monkeypatch.delenv(key, raising=False)
    env_override: dict[str, Any] = {"_env_file": None}
    settings = Settings(REMOTE_EMBEDDER_URL="https://embed.example.com/", **env_override)
    assert settings.APP_NAME == "rag-system"
    assert settings.REMOTE_EMBEDDER_URL == "https://embed.example.com"
    assert settings.VECTOR_DB_URL is None
    assert settings.GENERATION_BASE_URL == "https://api.groq.com/openai/v1"


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(**{"_env_file": None, **BASE, "FILE_DEFAULT_OVERLAP_SIZE": 100})


def test_the_remote_embedder_needs_an_address():
    with pytest.raises(ValidationError):
        Settings(**{"_env_file": None, **BASE, "REMOTE_EMBEDDER_URL": None})


def test_whitespace_remote_embedder_url_is_rejected():
    with pytest.raises(ValidationError):
        Settings(**{"_env_file": None, **BASE, "REMOTE_EMBEDDER_URL": "   "})


def test_urls_must_include_http_scheme():
    with pytest.raises(ValidationError):
        Settings(**{"_env_file": None, **BASE, "REMOTE_EMBEDDER_URL": "embedder.test"})


def test_empty_env_values_do_not_break_optional_or_default_fields(monkeypatch, tmp_path):
    monkeypatch.delenv("REMOTE_EMBEDDER_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                'REMOTE_EMBEDDER_URL="https://embed.example.com"',
                'VECTOR_DB_URL=""',
                'GENERATION_BASE_URL=""',
                'GENERATION_API_KEY=""',
                'GENERATION_REASONING_EFFORT=""',
                'JUDGE_BACKEND=""',
                'JUDGE_BASE_URL=""',
                'JUDGE_API_KEY=""',
                'JUDGE_MODEL_ID=""',
                'JUDGE_REASONING_EFFORT=""',
            ]
        ),
        encoding="utf-8",
    )
    env_override: dict[str, Any] = {"_env_file": env_file}
    settings = Settings(**env_override)
    assert settings.REMOTE_EMBEDDER_URL == "https://embed.example.com"
    assert settings.VECTOR_DB_URL is None
    assert settings.GENERATION_BASE_URL == "https://api.groq.com/openai/v1"
    assert settings.GENERATION_API_KEY is None
    assert settings.GENERATION_REASONING_EFFORT is None
    assert settings.JUDGE_BACKEND is None
    assert settings.JUDGE_BASE_URL is None
    assert settings.JUDGE_API_KEY is None
    assert settings.JUDGE_MODEL_ID is None
    assert settings.JUDGE_REASONING_EFFORT is None


def test_allowed_types_are_normalized():
    settings = Settings(
        **{"_env_file": None, **BASE, "FILE_ALLOWED_TYPES": [".PDF", " txt ", "pdf"]}
    )
    assert settings.FILE_ALLOWED_TYPES == ["pdf", "txt"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"FILE_MAX_SIZE": 0},
        {"EMBEDDING_MODEL_SIZE": 0},
        {"FILE_ALLOWED_TYPES": ["  "]},
        {"DATA_DIR": "   "},
    ],
)
def test_invalid_bounds_and_blank_values_are_rejected(overrides):
    with pytest.raises(ValidationError):
        Settings(**{"_env_file": None, **BASE, **overrides})
