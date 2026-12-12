import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ResponseHandlingException

from src.api.routes.ask import ask_router
from src.api.routes.base import base_router, health_router
from src.api.routes.data import data_router
from src.api.routes.search import search_router
from src.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP ---
    get_settings()

    yield
    # --- SHUTDOWN ---


app = FastAPI(lifespan=lifespan)


@app.exception_handler(ResponseHandlingException)
async def vector_database_unreachable(request: Request, exc: ResponseHandlingException):
    logging.getLogger(__name__).error("Vector database error: %s", exc)
    return JSONResponse(
        status_code=503, content={"detail": "The vector database is not reachable"}
    )


app.include_router(base_router)
app.include_router(health_router)
app.include_router(data_router)
app.include_router(search_router)
app.include_router(ask_router)
