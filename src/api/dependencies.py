from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from fastapi import Path as PathParam

from src.config import Settings, get_settings
from src.core.llm.base import LLMClient
from src.core.llm.factory import llm_from_settings
from src.stores.embedding.base import Embedder
from src.stores.embedding.remote_embedder import RemoteEmbedder
from src.stores.reranking.base import Reranker
from src.stores.reranking.remote_reranker import RemoteReranker
from src.stores.vectordb.base import VectorStore
from src.stores.vectordb.qdrant import QdrantStore


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    if not s.REMOTE_EMBEDDER_URL:
        raise RuntimeError("REMOTE_EMBEDDER_URL is required for the remote embedder")
    return RemoteEmbedder(base_url=s.REMOTE_EMBEDDER_URL, dimension=s.EMBEDDING_MODEL_SIZE)


@lru_cache
def get_vector_store() -> VectorStore:
    s = get_settings()
    return QdrantStore(
        s.VECTOR_DB_PATH, s.VECTOR_DB_DISTANCE_METHOD, url=s.VECTOR_DB_URL
    )


@lru_cache
def get_reranker() -> Reranker:
    s = get_settings()
    if not s.REMOTE_EMBEDDER_URL:
        raise RuntimeError("REMOTE_EMBEDDER_URL is required for the remote reranker")
    return RemoteReranker(s.REMOTE_EMBEDDER_URL)


@lru_cache
def get_llm() -> LLMClient:
    return llm_from_settings(get_settings())


@lru_cache
def get_judge_llm() -> LLMClient:
    return llm_from_settings(get_settings(), judge=True)


SettingsDep = Annotated[Settings, Depends(get_settings)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
StoreDep = Annotated[VectorStore, Depends(get_vector_store)]
LLMDep = Annotated[LLMClient, Depends(get_llm)]
ProjectId = Annotated[str, PathParam(pattern=r"^[A-Za-z0-9_-]{1,64}$")]

