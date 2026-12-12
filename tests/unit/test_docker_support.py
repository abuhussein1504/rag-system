import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from src.api.dependencies import get_llm, get_vector_store
from src.config import Settings
from src.main import app
from src.models.enums import DistanceMethod
from src.stores.vectordb import qdrant as qdrant_module
from src.stores.vectordb.qdrant import QdrantStore
from tests.unit.test_config import BASE


class RecordingClient:
    created_with: dict = {}

    def __init__(self, **kwargs):
        RecordingClient.created_with = kwargs


def test_a_server_url_selects_server_mode(monkeypatch):
    monkeypatch.setattr(qdrant_module, "QdrantClient", RecordingClient)
    QdrantStore(url="http://qdrant:6333")
    assert RecordingClient.created_with == {"url": "http://qdrant:6333"}


def test_the_url_wins_over_the_local_path(monkeypatch, tmp_path):
    monkeypatch.setattr(qdrant_module, "QdrantClient", RecordingClient)
    QdrantStore(str(tmp_path / "local"), DistanceMethod.COSINE, url="http://qdrant:6333")
    assert RecordingClient.created_with == {"url": "http://qdrant:6333"}
    assert not (tmp_path / "local").exists()  # no local database was created


def test_without_a_url_the_local_folder_is_used(monkeypatch, tmp_path):
    monkeypatch.setattr(qdrant_module, "QdrantClient", RecordingClient)
    QdrantStore(str(tmp_path / "local"))
    assert RecordingClient.created_with == {"path": str((tmp_path / "local").resolve())}
    assert (tmp_path / "local").is_dir()


def test_neither_url_nor_path_is_an_error():
    with pytest.raises(ValueError):
        QdrantStore()


def test_server_mode_is_off_by_default():
    settings = Settings(**{"_env_file": None, **BASE})
    assert settings.VECTOR_DB_URL is None

def test_health_endpoint_needs_no_other_service(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


class UnreachableStore:
    def count(self, collection):
        raise ResponseHandlingException(ConnectionError("connection refused"))

    def search(self, collection, vector, k):
        raise ResponseHandlingException(ConnectionError("connection refused"))


def test_a_database_outage_is_a_503_not_a_crash(client):
    app.dependency_overrides[get_vector_store] = lambda: UnreachableStore()
    app.dependency_overrides[get_llm] = lambda: object()

    ask = client.post("/api/ask/p1", json={"question": "hello there"})
    search = client.post("/api/search/p1", json={"query": "hello there"})
    for response in (ask, search):
        assert response.status_code == 503
        assert response.json() == {"detail": "The vector database is not reachable"}
