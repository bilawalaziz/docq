from fastapi import APIRouter, Request
from app.core.logging import get_logger

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(req: Request):
    logger = getattr(req.state, "logger", get_logger(__name__))
    logger.info("health check requested")
    return {"status": "OK"}
