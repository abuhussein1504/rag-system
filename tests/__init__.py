"""Tests carry their own settings, so they never depend on a local .env or on CI variables."""

import os

_TEST_ENV = {
    "APP_NAME": "rag-system-test",
    "APP_VERSION": "0",
    "FILE_ALLOWED_TYPES": '["txt","md"]',
    "FILE_MAX_SIZE": "1",
    "DATA_DIR": "data",
    "FILE_DEFAULT_CHUNK_SIZE": "1000",
    "FILE_DEFAULT_OVERLAP_SIZE": "200",
    "EMBEDDING_BACKEND": "remote",
    "EMBEDDING_MODEL_ID": "test-model",
    "EMBEDDING_MODEL_SIZE": "768",
    "VECTOR_DB_BACKEND": "qdrant",
    "VECTOR_DB_PATH": "data/indexes/qdrant",
}
for _key, _value in _TEST_ENV.items():
    os.environ.setdefault(_key, _value)
