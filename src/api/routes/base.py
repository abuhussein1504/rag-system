from typing import Annotated

from fastapi import APIRouter, Depends

from src.config import Settings, get_settings

base_router = APIRouter(prefix="/api/info", tags=["base"])
health_router = APIRouter(prefix="/api", tags=["base"])

SettingsDep = Annotated[Settings, Depends(get_settings)]


@base_router.get("/")
def info(settings: SettingsDep):
    return {"name": settings.APP_NAME, "version": settings.APP_VERSION}


@health_router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
