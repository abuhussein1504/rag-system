from functools import lru_cache
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.models.enums import (
    DistanceMethod,
    EmbeddingBackend,
    GenerationBackend,
    RetrieverName,
    VectorDBBackend,
)


def _strip_optional(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _clean_url(value: Any) -> Any:
    cleaned = _strip_optional(value)
    if isinstance(cleaned, str):
        return cleaned.rstrip("/")
    return cleaned


def _validate_http_url(value: str | None) -> str | None:
    if value is not None and not value.lower().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # APP
    APP_NAME: str = "rag-system"
    APP_VERSION: str = "0.1.0"

    # FILES & CHUNKING
    DATA_DIR: str = "data"
    FILE_ALLOWED_TYPES: list[str] = Field(
        default_factory=lambda: ["pdf", "txt", "md", "csv", "docx", "html", "htm"],
        min_length=1,
    )
    FILE_MAX_SIZE: int = Field(default=10, gt=0)
    FILE_DEFAULT_CHUNK_SIZE: int = Field(default=1000, gt=0)
    FILE_DEFAULT_OVERLAP_SIZE: int = Field(default=200, ge=0)

    # EMBEDDING
    EMBEDDING_BACKEND: EmbeddingBackend = EmbeddingBackend.REMOTE
    EMBEDDING_MODEL_ID: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_MODEL_SIZE: int = Field(default=768, gt=0)
    REMOTE_EMBEDDER_URL: str | None = None

    # VECTOR DATABASE
    VECTOR_DB_BACKEND: VectorDBBackend = VectorDBBackend.QDRANT
    VECTOR_DB_DISTANCE_METHOD: DistanceMethod = DistanceMethod.COSINE
    VECTOR_DB_PATH: str = "data/indexes/qdrant"
    VECTOR_DB_URL: str | None = None

    # RETRIEVAL
    DEFAULT_RETRIEVER: RetrieverName = RetrieverName.HYBRID

    # GENERATION
    GENERATION_BACKEND: GenerationBackend = GenerationBackend.OPENAI_COMPATIBLE
    GENERATION_BASE_URL: str | None = "https://api.groq.com/openai/v1"
    GENERATION_API_KEY: SecretStr | None = None
    GENERATION_MODEL_ID: str = "openai/gpt-oss-20b"
    GENERATION_TEMPERATURE: float = Field(default=0.0, ge=0, le=2)
    GENERATION_REASONING_EFFORT: str | None = None

    # JUDGE
    JUDGE_BACKEND: GenerationBackend | None = None
    JUDGE_BASE_URL: str | None = None
    JUDGE_API_KEY: SecretStr | None = None
    JUDGE_MODEL_ID: str | None = None
    JUDGE_REASONING_EFFORT: str | None = None

    @field_validator(
        "APP_NAME",
        "APP_VERSION",
        "DATA_DIR",
        "EMBEDDING_MODEL_ID",
        "VECTOR_DB_PATH",
        "GENERATION_MODEL_ID",
        mode="before",
    )
    @classmethod
    def _strip_required_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Value must not be empty")
            return stripped
        return value

    @field_validator(
        "GENERATION_API_KEY",
        "GENERATION_REASONING_EFFORT",
        "JUDGE_BACKEND",
        "JUDGE_API_KEY",
        "JUDGE_MODEL_ID",
        "JUDGE_REASONING_EFFORT",
        mode="before",
    )
    @classmethod
    def _empty_optional_to_none(cls, value: Any) -> Any:
        return _strip_optional(value)

    @field_validator(
        "REMOTE_EMBEDDER_URL",
        "VECTOR_DB_URL",
        "GENERATION_BASE_URL",
        "JUDGE_BASE_URL",
        mode="before",
    )
    @classmethod
    def _normalize_url(cls, value: Any) -> Any:
        return _clean_url(value)

    @field_validator(
        "REMOTE_EMBEDDER_URL",
        "VECTOR_DB_URL",
        "GENERATION_BASE_URL",
        "JUDGE_BASE_URL",
        mode="after",
    )
    @classmethod
    def _check_http_url(cls, value: str | None) -> str | None:
        return _validate_http_url(value)

    @field_validator("FILE_ALLOWED_TYPES", mode="after")
    @classmethod
    def _normalize_allowed_types(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip().lower().lstrip(".") for item in value if item.strip()]
        if not cleaned:
            raise ValueError("FILE_ALLOWED_TYPES must contain at least one extension")
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def _check_embedder_url(self) -> "Settings":
        if self.EMBEDDING_BACKEND == EmbeddingBackend.REMOTE and not self.REMOTE_EMBEDDER_URL:
            raise ValueError("REMOTE_EMBEDDER_URL is required when EMBEDDING_BACKEND is remote")
        return self

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.FILE_DEFAULT_OVERLAP_SIZE >= self.FILE_DEFAULT_CHUNK_SIZE:
            raise ValueError("FILE_DEFAULT_OVERLAP_SIZE must be smaller than chunk size")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
