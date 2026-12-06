"""FastAPI application entrypoint with lifespan-managed Redis memory and Mission Control UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes import router as api_router
from app.bus.message_bus import MessageBus
from app.config import get_settings
from app.llm.providers import LLMRouter
from app.memory.redis_store import RedisMemoryStore
from app.orchestrator.engine import HierarchicalOrchestrator

WEB_DIR = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Redis memory store, message bus, and hierarchical orchestrator."""
    settings = get_settings()
    memory = RedisMemoryStore(settings=settings)
    await memory.connect()

    bus = MessageBus(redis_client=memory.client)
    llm = LLMRouter(settings=settings)
    orchestrator = HierarchicalOrchestrator(
        memory=memory,
        bus=bus,
        llm=llm,
        settings=settings,
    )

    app.state.settings = settings
    app.state.memory = memory
    app.state.bus = bus
    app.state.orchestrator = orchestrator
    app.state.background_tasks = set()

    try:
        yield
    finally:
        for task in list(app.state.background_tasks):
            task.cancel()
        await memory.close()


def create_app() -> FastAPI:
    """Construct configured FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Hierarchical Multi-Agent Platform with LLM DAG planning, agent evaluation, "
            "self-debugging workflows, A2A message bus, and Redis-backed conversational memory."
        ),
        lifespan=lifespan,
    )
    application.include_router(api_router)

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def mission_control() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    return application


app = create_app()
