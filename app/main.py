from sqlalchemy import text
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from fastapi import FastAPI, Request
from app.core.logging import setup_logging, get_logger
from app.api.health import router as health_router
from app.api.documents import router as document_router
from app.api.prompts import router as prompt_router
from app.api.query import router as query_router
from app.api.search import router as search_router
from app.api.system import router as system_router
from app.db.session import engine
from app.db.base import Base
from langfuse import get_client
from prometheus_client import make_asgi_app

logger = get_logger(__name__)
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    logger.info("Database tables created and pgvector enabled")
    yield
    await engine.dispose()


def create_app() -> FastAPI:
    setup_logging()
    app = FastAPI(lifespan=lifespan, title="DocQ", version="0.0.1")

    @app.middleware
    async def add_req_id(req: Request, call_next):
        session_id = req.headers.get("X-Session-Id", str(uuid.uuid4()))
        req_id = req.headers.get("X-Request-ID", str(uuid.uuid4()))
        request_id_ctx.set(req_id)
        req_logger = logger.bind(request_id=req_id)
        req.state.logger = req_logger
        response = call_next(req)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Session-ID"] = session_id
        return response

    app.include_router(health_router)
    app.include_router(document_router)
    app.include_router(query_router)
    app.include_router(search_router)
    app.include_router(prompt_router)
    app.include_router(system_router)
    # No request content, so it stays outside auth.
    app.mount("/metrics", make_asgi_app())

    return app


app = create_app()


logger.info("verifying Langfuse connection...")
get_client().create_event(name="startup", metadata={"app": "docq"})
get_client().flush()
